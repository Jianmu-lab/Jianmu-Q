"""Append-only workflow resource evidence; never stores prompts or credentials."""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from user_input_metrics import load_user_input_metrics

METRICS_ENV = "JIANMU_METRICS_PATH"
STAGE_ENV = "JIANMU_METRICS_STAGE"


def emit(event, path=None):
    path = path or os.environ.get(METRICS_ENV)
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    event = dict(event, recorded_at=dt.datetime.now(dt.timezone.utc).isoformat())
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def metrics_path(run_directory):
    return os.path.join(run_directory, "audit", "resource_events.jsonl")


@contextmanager
def stage_execution(log_path):
    """Environment is passed to the child, without modifying the controller."""
    path = os.path.join(os.path.dirname(os.path.dirname(log_path)), "resource_events.jsonl")
    stage = os.path.basename(log_path).split("_attempt")[0].removesuffix(".log")
    attempt = uuid.uuid4().hex
    started = time.perf_counter()
    emit({"kind": "stage_start", "stage": stage, "attempt_id": attempt}, path)
    status = "failed"
    try:
        yield dict(os.environ, **{METRICS_ENV: path, STAGE_ENV: stage})
        status = "completed"
    finally:
        emit({"kind": "stage_end", "stage": stage, "attempt_id": attempt,
              "status": status, "elapsed_seconds": time.perf_counter() - started}, path)


def _usage(value):
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    details = value.get("completion_tokens_details") or {}
    prompt_details = value.get("prompt_tokens_details") or {}
    return {
        "input_tokens": value.get("prompt_tokens"),
        "output_tokens": value.get("completion_tokens"),
        "total_tokens": value.get("total_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "cached_input_tokens": prompt_details.get("cached_tokens"),
    }


def OpenAI(*args, **kwargs):
    """SDK client with measured completions, including streamed usage chunks."""
    from openai import OpenAI as SDKOpenAI
    client = SDKOpenAI(*args, **kwargs)
    original = client.chat.completions.create

    def create(*call_args, **options):
        if not os.environ.get(METRICS_ENV):
            return original(*call_args, **options)
        if options.get("stream"):
            options["stream_options"] = dict(options.get("stream_options") or {}, include_usage=True)
        event = {"kind": "llm_call", "stage": os.environ.get(STAGE_ENV, "unknown"),
                 "model": options.get("model"), "status": "failed"}
        started = time.perf_counter()

        def finish():
            event["elapsed_seconds"] = time.perf_counter() - started
            emit(event)

        try:
            response = original(*call_args, **options)
        except BaseException:
            finish()
            raise
        if not options.get("stream"):
            event.update(_usage(getattr(response, "usage", None)), status="completed")
            finish()
            return response

        def chunks():
            try:
                for chunk in response:
                    if getattr(chunk, "usage", None) is not None:
                        event.update(_usage(chunk.usage))
                    yield chunk
                event["status"] = "completed"
            finally:
                try:
                    response.close()
                finally:
                    finish()
        return chunks()

    client.chat.completions.create = create
    return client


TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens", "cached_input_tokens")


def summarize(run_directory, stages=None):
    path = metrics_path(run_directory)
    events = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    events.append(json.loads(line))
    rows = defaultdict(lambda: {"attempts": 0, "stage_seconds": 0.0,
                               "llm_calls": 0, "failed_llm_calls": 0, "llm_seconds": 0.0,
                               "usage_missing_calls": 0,
                               **{field: None for field in TOKEN_FIELDS}})
    for stage, record in (stages or {}).items():
        rows[stage]["status"] = record.get("status", "unknown")
    for event in events:
        row = rows[event["stage"]]
        if event["kind"] == "stage_end":
            row["attempts"] += 1
            row["stage_seconds"] += event["elapsed_seconds"]
        elif event["kind"] == "llm_call":
            row["llm_calls"] += 1
            row["llm_seconds"] += event["elapsed_seconds"]
            row["failed_llm_calls"] += event["status"] != "completed"
            row["usage_missing_calls"] += any(event.get(k) is None for k in TOKEN_FIELDS[:3])
            for field in TOKEN_FIELDS:
                if event.get(field) is not None:
                    row[field] = (row[field] or 0) + event[field]
    for row in rows.values():
        if not row["attempts"]:
            row["stage_seconds"] = None
    totals = {field: None for field in TOKEN_FIELDS}
    for field in TOKEN_FIELDS:
        values = [row[field] for row in rows.values() if row[field] is not None]
        if values:
            totals[field] = sum(values)
    measured_times = [r["stage_seconds"] for r in rows.values() if r["stage_seconds"] is not None]
    totals.update(llm_seconds=sum(r["llm_seconds"] for r in rows.values()),
                  stage_seconds=sum(measured_times) if measured_times else None,
                  usage_missing_calls=sum(r["usage_missing_calls"] for r in rows.values()))
    input_metrics = load_user_input_metrics(run_directory)
    return {"schema_version": "1.0", "events_path": path, "stages": dict(rows), "totals": totals,
            "original_user_input_tokens": input_metrics["original_user_input_tokens"],
            "user_input_metrics": input_metrics,
            "scope": "Cumulative recorded attempts, including failures and retries. Stage and LLM times overlap. "
                     "LLM duration includes network wait and generation, not isolated internal reasoning. "
                     "Missing usage is unknown; token sums cover reported usage only. Reasoning tokens are a subset of output. "
                     "Report snapshot includes Agent10 LLM usage, but excludes its unfinished stage and document conversion. "
                     "Unrecorded historical or reused work has no measured duration."}


def markdown_table(summary):
    def value(v):
        return "N/A" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["## Workflow resource usage", "", summary["scope"], "",
             "| Stage | Status | Attempts | Stage time (s) | LLM time (s) | LLM calls | Input tokens | Output tokens | Total tokens | Reasoning tokens | Cached input tokens | Calls missing usage |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    input_metrics = summary.get("user_input_metrics", {})
    input_lines = [
        "Original user input length (local estimate; counted once): **{} tokens**."
        .format(value(summary.get("original_user_input_tokens"))),
        "Clarification answers (separate local estimate): {} tokens. Encoding: `{}`. Source: `{}`."
        .format(value(input_metrics.get("clarification_answer_tokens")), input_metrics.get("encoding", "unknown"), input_metrics.get("source", "unavailable")),
        "Counts use compact sorted JSON of submitted scientific fields, including field names, punctuation and UI selections/defaults. "
        "They exclude system prompts, generated questions, agent outputs and repeated context; they measure input length, not scientific complexity or API billing.",
    ]
    if input_metrics.get("source_note"):
        input_lines.append(input_metrics["source_note"])
    lines[4:4] = input_lines + [""]
    for stage, row in summary["stages"].items():
        cells = [stage, row.get("status", "recorded"), row["attempts"], row["stage_seconds"],
                 row["llm_seconds"], row["llm_calls"], *[row[k] for k in TOKEN_FIELDS], row["usage_missing_calls"]]
        lines.append("| " + " | ".join(value(v) for v in cells) + " |")
    totals = summary["totals"]
    lines += ["", "Recorded totals: " + "; ".join(f"{k}={value(v)}" for k, v in totals.items()) + ".", ""]
    return "\n".join(lines)
