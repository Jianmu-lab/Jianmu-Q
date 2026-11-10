"""Offline checks for measured usage; no provider credentials are needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
import resource_metrics as metrics


class Stream:
    def __init__(self, chunks, fail=False):
        self.chunks, self.fail, self.closed = chunks, fail, False

    def __iter__(self):
        yield from self.chunks
        if self.fail:
            raise RuntimeError("connection interrupted")

    def close(self):
        self.closed = True


class ResourceMetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = metrics.metrics_path(self.tmp.name)
        self.env = patch.dict(os.environ, {metrics.METRICS_ENV: self.path,
                                          metrics.STAGE_ENV: "agent1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def client(self, create):
        client = NS(chat=NS(completions=NS(create=create)))
        sdk = patch.dict(sys.modules, {"openai": NS(OpenAI=lambda **kw: client)})
        sdk.start()
        self.addCleanup(sdk.stop)
        return metrics.OpenAI()

    def test_stream_usage_and_reasoning_are_not_double_counted(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
                 "completion_tokens_details": {"reasoning_tokens": 30},
                 "prompt_tokens_details": {"cached_tokens": 20}}
        stream = Stream([NS(choices=["text"], usage=None), NS(choices=[], usage=usage)])
        options = {}
        def create(**kw):
            options.update(kw)
            return stream
        result = list(self.client(create).chat.completions.create(model="test", stream=True))
        self.assertEqual(len(result), 2)
        self.assertTrue(stream.closed)
        self.assertTrue(options["stream_options"]["include_usage"])
        summary = metrics.summarize(self.tmp.name)
        self.assertEqual(summary["totals"]["total_tokens"], 140)
        self.assertEqual(summary["totals"]["reasoning_tokens"], 30)
        self.assertEqual(summary["totals"]["usage_missing_calls"], 0)
        self.assertIn("140", metrics.markdown_table(summary))

    def test_stream_failure_and_retry_accumulate(self):
        streams = iter([Stream([NS(usage=None)], fail=True), Stream([NS(usage=None)])])
        client = self.client(lambda **kw: next(streams))
        with self.assertRaises(RuntimeError):
            list(client.chat.completions.create(model="test", stream=True))
        list(client.chat.completions.create(model="test", stream=True))
        row = metrics.summarize(self.tmp.name)["stages"]["agent1"]
        self.assertEqual(row["llm_calls"], 2)
        self.assertEqual(row["failed_llm_calls"], 1)
        self.assertEqual(row["usage_missing_calls"], 2)
        self.assertIsNone(row["total_tokens"])

    def test_nonstream_usage_and_request_failure(self):
        client = self.client(lambda **kw: NS(usage={"prompt_tokens": 2,
                            "completion_tokens": 3, "total_tokens": 5}))
        client.chat.completions.create(model="test")
        def fail(**kw):
            raise RuntimeError("unavailable")
        with self.assertRaises(RuntimeError):
            self.client(fail).chat.completions.create(model="test")
        summary = metrics.summarize(self.tmp.name)
        self.assertEqual(summary["totals"]["total_tokens"], 5)
        self.assertEqual(summary["totals"]["usage_missing_calls"], 1)

    def test_stage_attempts_survive_resume_and_child_inherits_context(self):
        log = str(Path(self.tmp.name) / "audit" / "stage_logs" / "vqe.log")
        for status in (0, 1):
            try:
                with metrics.stage_execution(log) as env:
                    subprocess.run([sys.executable, "-c",
                        "import os; assert os.environ['JIANMU_METRICS_STAGE'] == 'vqe'"],
                        env=env, check=True)
                    if status:
                        raise RuntimeError("failed stage")
            except RuntimeError:
                pass
        summary = metrics.summarize(self.tmp.name, {"vqe": {"status": "failed"},
                                                   "agent2": {"status": "completed"}})
        self.assertEqual(summary["stages"]["vqe"]["attempts"], 2)
        self.assertGreater(summary["stages"]["vqe"]["stage_seconds"], 0)
        self.assertIsNone(summary["stages"]["agent2"]["stage_seconds"])
        events = [json.loads(line) for line in Path(self.path).read_text().splitlines()]
        self.assertEqual([e["status"] for e in events if e["kind"] == "stage_end"],
                         ["completed", "failed"])


if __name__ == "__main__":
    unittest.main()
