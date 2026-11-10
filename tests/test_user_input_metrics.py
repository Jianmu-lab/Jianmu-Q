"""A fixed, local input-length measure must stay separate from billed usage."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
from user_input_metrics import (
    snapshot_user_input, snapshot_from_run_spec, count_user_input,
    load_user_input_metrics, _canonical, _encoding, SNAPSHOT_FILE, METRICS_FILE,
)
from resource_metrics import summarize, emit, markdown_table, metrics_path
from pipeline_runtime import validate_config, _new_manifest, _save


def config():
    return {
        "model": "模型 M: L = ψ̄(iγ∂ − m)ψ", "parameters": {"m": 0.5, "L": 5},
        "bra": {"kind": "sector_eigenstate", "level_index": 1, "quantum_numbers": {"charge": 0}},
        "ket": "真空 vacuum", "observable": {
            "expression": "<ψ|O|ψ>", "components": ["real"], "maximum_points": 10000},
        "llm": "gpt-6-sol", "hardware_validation": False, "through": "crosscheck",
        "api_key": "excluded-secret", "database": "/irrelevant/database",
    }


class UserInputMetricsTests(unittest.TestCase):
    def test_count_matches_fixed_encoding_on_canonical_scientific_payload(self):
        snapshot = snapshot_user_input(config())
        metric = count_user_input(snapshot)
        self.assertEqual(metric["status"], "counted")
        expected = len(_encoding().encode(_canonical(snapshot["scientific_input"]), disallowed_special=()))
        self.assertEqual(metric["original_user_input_tokens"], expected)
        self.assertEqual(metric["characters"], len(_canonical(snapshot["scientific_input"])))
        self.assertEqual(metric["clarification_answer_tokens"], 0)
        serialized = json.dumps(snapshot)
        for excluded in ("excluded-secret", "maximum_points", "hardware_validation", "gpt-6-sol", "/irrelevant/database"):
            self.assertNotIn(excluded, serialized)
        self.assertIsInstance(snapshot["scientific_input"]["external_states"]["phi"], dict)

    def test_model_provider_execution_settings_and_json_order_do_not_change_count(self):
        original = config()
        changed = dict(reversed(list(original.items())))
        changed.update(llm="gemini-other", through="final_report", vqe_runtime={"max_iterations": 999},
                       hardware_validation=True, api_key="different")
        changed["observable"] = {**original["observable"], "maximum_points": 3}
        one, two = count_user_input(snapshot_user_input(original)), count_user_input(snapshot_user_input(changed))
        self.assertEqual(one["original_user_input_tokens"], two["original_user_input_tokens"])
        self.assertEqual(one["content_sha256"], two["content_sha256"])

    def test_clarification_answers_are_separate_and_generated_questions_are_excluded(self):
        initial = count_user_input(snapshot_user_input(config()))
        cfg = config()
        cfg["clarifications"] = [{"question": "very long generated question " * 100, "answer": "Use charge zero."}]
        snapshot = snapshot_user_input(cfg)
        metric = count_user_input(snapshot)
        self.assertEqual(initial["original_user_input_tokens"], metric["original_user_input_tokens"])
        self.assertGreater(metric["clarification_answer_tokens"], 0)
        self.assertEqual(metric["clarification_count"], 1)
        self.assertNotIn("question", json.dumps(snapshot))

    def test_tokenizer_special_markers_are_plain_input_text(self):
        cfg = config()
        cfg["model"] = "<|endoftext|> <|endofprompt|> 用户文本"
        self.assertEqual(count_user_input(snapshot_user_input(cfg))["status"], "counted")

    def test_missing_tokenizer_produces_unknown_count_not_a_guess(self):
        with patch("user_input_metrics._encoding", side_effect=ImportError("not installed")):
            metric = count_user_input(snapshot_user_input(config()))
        self.assertEqual(metric["status"], "unavailable")
        self.assertIsNone(metric["original_user_input_tokens"])
        self.assertGreater(metric["characters"], 0)

    def test_legacy_config_counts_parameters_once(self):
        cfg = config()
        legacy = {"agent1": {"model_input": cfg["model"], "observable": cfg["observable"],
                             "external_states": {"phi": cfg["bra"], "psi": cfg["ket"]}},
                  "user_parameters": cfg["parameters"], "physical_parameters": {"m": 0.5},
                  "simulation_parameters": {"L": 5}, "parameter_groups": {"physical": {"m": 0.5}}}
        self.assertEqual(snapshot_user_input(cfg)["scientific_input"], snapshot_user_input(legacy)["scientific_input"])

    def test_retry_usage_accumulates_but_original_input_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, SNAPSHOT_FILE)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(snapshot_user_input(config())))
            first = summarize(tmp)
            for _ in range(3):
                emit({"kind": "llm_call", "stage": "agent1", "model": "test", "status": "completed",
                      "elapsed_seconds": 0.1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15}, metrics_path(tmp))
            repeated = summarize(tmp)
            self.assertEqual(first["original_user_input_tokens"], repeated["original_user_input_tokens"])
            self.assertEqual(repeated["totals"]["total_tokens"], 45)
            report = markdown_table(repeated)
            self.assertIn(f'**{first["original_user_input_tokens"]} tokens**', report)
            self.assertIn("not scientific complexity", report)

    def test_historical_fallback_is_labeled_and_does_not_modify_saved_inputs(self):
        cfg = config()
        spec = {"user_input": {"model": cfg["model"], "parameters": cfg["parameters"],
                "observable": cfg["observable"], "external_states": {"phi": "expanded state description", "psi": cfg["ket"]}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "inputs/run_spec.json")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(spec))
            before = path.read_bytes()
            metric = load_user_input_metrics(tmp)
            self.assertEqual(metric["source"], "run_spec_fallback")
            self.assertIn("Reconstructed", metric["source_note"])
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(Path(tmp, SNAPSHOT_FILE).exists())

    def test_new_manifest_snapshots_raw_input_before_expansion_and_survives_config_edits(self):
        # Build a valid config with the established benchmark observable schema.
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "benchmarks/schwinger/config.json").read_text())
        cfg["api_key"] = "must-not-be-snapshotted"
        with tempfile.TemporaryDirectory() as tmp:
            cfg["run_root"] = str(Path(tmp, "runs"))
            config_path = Path(tmp, "config.json")
            config_path.write_text(json.dumps(cfg))
            normalized = validate_config(copy.deepcopy(cfg), str(root / "workflow"))
            manifest, manifest_path = _new_manifest(str(config_path), normalized, str(root / "workflow"), "test_input_metrics")
            run_directory = manifest["run_directory"]
            saved = json.loads(Path(run_directory, SNAPSHOT_FILE).read_text())
            self.assertEqual(saved, snapshot_user_input(cfg))
            self.assertNotIn("must-not-be-snapshotted", json.dumps(saved))
            self.assertIn("original_user_input", manifest["artifacts"])
            metric = load_user_input_metrics(run_directory)
            self.assertEqual(metric["status"], "counted")
            config_path.write_text(json.dumps(config()))
            self.assertEqual(metric, load_user_input_metrics(run_directory))
            _save(manifest_path, manifest)
            resource = json.loads(Path(run_directory, "audit/resource_usage.json").read_text())
            self.assertEqual(resource["original_user_input_tokens"], metric["original_user_input_tokens"])

    def test_final_report_evidence_contains_the_separate_input_metric(self):
        from agent10_final_report import collect_report_evidence
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_path = Path(tmp, SNAPSHOT_FILE)
            snapshot_path.parent.mkdir(parents=True)
            snapshot_path.write_text(json.dumps(snapshot_user_input(config())))
            artifacts = {}
            names = ("run_spec", "agent1_theory_contract", "agent2_discretization_contract",
                "agent2_parameter_contract", "agent3_mapping_contract", "agent4_state_design_contract",
                "agent4_observable_design_contract", "vqe_result", "measurement_result", "scipy_reference",
                "itensor_reference", "crosscheck_result")
            for name in names:
                path = Path(tmp, name + ".json")
                path.write_text(json.dumps({"name": name}))
                artifacts[name] = {"path": str(path)}
            evidence = collect_report_evidence({"run_id": "test", "run_directory": tmp, "artifacts": artifacts})
            usage = evidence["resource_usage"]
            self.assertEqual(usage["user_input_metrics"]["source"], "submitted_config")
            self.assertGreater(usage["original_user_input_tokens"], 0)
            self.assertIsNone(usage["totals"]["input_tokens"])

    def test_unavailable_saved_metric_can_recover_after_tokenizer_becomes_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp, SNAPSHOT_FILE)
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text(json.dumps(snapshot_user_input(config())))
            metric = Path(tmp, METRICS_FILE)
            metric.parent.mkdir(parents=True)
            metric.write_text(json.dumps({"status": "unavailable", "original_user_input_tokens": None}))
            self.assertEqual(load_user_input_metrics(tmp)["status"], "counted")


if __name__ == "__main__":
    unittest.main()
