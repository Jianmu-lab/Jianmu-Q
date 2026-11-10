"""Local, reproducible input-length estimates, separate from provider usage."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from functools import lru_cache
from importlib.metadata import version

ENCODING = "o200k_base"
SNAPSHOT_FILE = os.path.join("inputs", "original_user_input.json")
METRICS_FILE = os.path.join("audit", "original_user_input_metrics.json")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def snapshot_user_input(config, source="submitted_config"):
    """Whitelist scientific fields before controller expansion/default injection.

    The compact JSON is a representation of submitted fields, including UI
    selections/defaults; it is not a reconstruction of literal user keystrokes.
    Execution settings, credentials and duplicate parameter groups are excluded.
    """
    legacy = "agent1" in config
    agent = config.get("agent1", {}) if legacy else config
    model = agent.get("model_input") if legacy else config.get("model")
    if legacy:
        parameters = config.get("user_parameters")
        if "physical_parameters" in config or "simulation_parameters" in config:
            parameters = {**config.get("physical_parameters", {}), **config.get("simulation_parameters", {})}
        states = agent.get("external_states") or {"phi": agent.get("final_state"), "psi": agent.get("initial_state")}
    else:
        parameters = config.get("parameters", {})
        states = config.get("states") or {"phi": config.get("bra"), "psi": config.get("ket")}
    observable = copy.deepcopy(agent.get("observable", {}))
    if isinstance(observable, dict):
        # These are schema bookkeeping and an execution guard, not science.
        observable.pop("observable_schema_version", None)
        observable.pop("maximum_points", None)
    scientific = {"model": model, "parameters": parameters or {},
                  "external_states": states, "observable": observable}
    conventions = agent.get("continuum_conventions")
    if conventions:
        scientific["continuum_conventions"] = conventions
    clarifications = agent.get("user_clarifications", []) if legacy else config.get("clarifications", [])
    answers = [item["answer"] for item in clarifications
               if isinstance(item, dict) and isinstance(item.get("answer"), str) and item["answer"].strip()]
    return copy.deepcopy({"schema_version": "1.0", "source": source,
                          "scientific_input": scientific, "clarification_answers": answers})


def snapshot_from_run_spec(run_spec):
    """Historical fallback is explicitly labeled; normalized input may be longer."""
    user = run_spec["user_input"]
    return snapshot_user_input({
        "model": user.get("model"), "parameters": user.get("parameters", {}),
        "states": user.get("external_states", {}), "observable": user.get("observable", {}),
        "continuum_conventions": user.get("continuum_conventions", {}),
        "clarifications": user.get("clarifications", []),
    }, source="run_spec_fallback")


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken
    return tiktoken.get_encoding(ENCODING)


def count_user_input(snapshot):
    text = _canonical(snapshot["scientific_input"])
    answers = snapshot.get("clarification_answers", [])
    result = {
        "schema_version": "1.0", "status": "counted", "source": snapshot["source"],
        "is_estimate": True, "encoding": ENCODING,
        "serialization": "compact sorted Unicode JSON; includes field names and punctuation",
        "fields": sorted(snapshot["scientific_input"]), "characters": len(text),
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "original_user_input_tokens": None, "clarification_answer_tokens": None,
        "clarification_count": len(answers),
        "scope": "Submitted scientific fields counted once, excluding execution settings, system prompts, "
                 "generated questions, agent outputs, retries and repeated context. Clarification answers "
                 "are separate. This measures input length, not scientific complexity or billed API usage.",
    }
    if snapshot["source"] != "submitted_config":
        result["source_note"] = "Reconstructed from saved/normalized fields; exact original submitted representation is unavailable."
    try:
        encoding = _encoding()
        # Treat special-token-looking strings as ordinary user text.
        result["original_user_input_tokens"] = len(encoding.encode(text, disallowed_special=()))
        result["clarification_answer_tokens"] = (
            len(encoding.encode(_canonical(answers), disallowed_special=())) if answers else 0
        )
        result["tokenizer_version"] = version("tiktoken")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        result["status"] = "unavailable"
        result["original_user_input_tokens"] = None
        result["clarification_answer_tokens"] = None
        result["reason"] = "Local tokenizer unavailable: {}".format(type(error).__name__)
    return result


def load_user_input_metrics(run_directory):
    metrics_path = os.path.join(run_directory, METRICS_FILE)
    if os.path.isfile(metrics_path):
        with open(metrics_path, encoding="utf-8") as handle:
            metrics = json.load(handle)
        if metrics.get("status") == "counted":
            return metrics
    snapshot_path = os.path.join(run_directory, SNAPSHOT_FILE)
    if os.path.isfile(snapshot_path):
        with open(snapshot_path, encoding="utf-8") as handle:
            return count_user_input(json.load(handle))
    spec_path = os.path.join(run_directory, "inputs", "run_spec.json")
    if os.path.isfile(spec_path):
        with open(spec_path, encoding="utf-8") as handle:
            return count_user_input(snapshot_from_run_spec(json.load(handle)))
    return {"status": "not_recorded", "original_user_input_tokens": None,
            "clarification_answer_tokens": None, "source": "unavailable", "encoding": ENCODING}
