"""Offline regressions for consolidated findings and bounded correction."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
from batch_validation import BatchValidationError, contract_findings, error_findings
from circuit_design_support import (
    extract_design_response, repair_design_response, validate_design_with_repair,
    validate_observable_contract,
)
from machine_contracts import validate_mapping_contract, validate_theory_contract
from parameter_contract import ParameterContractError, validate_parameter_contract
from review_protocol import extract_review_decision, automatic_revision_count
from agent3_translator import apply_mapping_correction, replay_mapping_corrections
from agent5_test_slim_qiskit import validate_generated_adapter, MODE_STATE_PREPARATION


def mapping():
    return {
        "schema_version": "1.0", "contract_type": "qubit_mapping",
        "qubits": {"count": 2, "ordering": ["q0", "q1"], "pauli_label_order": "qiskit_little_endian"},
        "hamiltonian": {"representation": "pauli_sum", "terms": [
            {"coefficient": 1, "pauli": p} for p in ("XX", "YY", "ZZ")]},
        "observable": {"representation": "pauli_sum", "terms": [{"pauli": "ZZ", "coefficient": 1}]},
        "physical_sector": {"required": False, "basis_rule": "all", "validation_tests": []},
    }


def observable():
    return {
        "schema_version": "1.1", "contract_type": "observable_measurement",
        "state_labels": ["phi"],
        "state_preparation_interface": {"treat_as_black_box": True, "required_operations": ["prepare"]},
        "measurement": {"protocol_id": "direct", "components": ["real"], "ancilla_qubits": 0,
            "circuit_recipe_ids": ["r"], "circuit_recipes": [
                {"recipe_id": "r", "component": "real", "operations": []}]},
        "time_evolution": {"required": False},
        "operator_recipes": [{"id": "O", "operations": []}],
        "reconstruction": {"rule": "r", "output_components": ["real"], "terms": [{"recipe_id": "r"}]},
    }


def broken_observable():
    candidate = observable()
    candidate["measurement"].update(ancilla_qubits="0 if z=0; 1 otherwise",
        circuit_recipe_ids={"z=0": ["r"]}, circuit_recipes={"z=0": []})
    return candidate


class BatchReviewTests(unittest.TestCase):
    def test_all_invalid_pauli_terms_are_reported_without_mutating_input(self):
        candidate = mapping()
        for i, p in enumerate(("X", "Y Y", "Z?")):
            candidate["hamiltonian"]["terms"][i]["pauli"] = p
        before = copy.deepcopy(candidate)
        with self.assertRaises(BatchValidationError) as caught:
            validate_mapping_contract(candidate)
        self.assertEqual([f["object"] for f in caught.exception.findings],
                         [f"hamiltonian.terms[{i}].pauli" for i in range(3)])
        self.assertEqual(candidate, before)

    def test_mapping_partial_patch_retains_candidate_and_reports_remaining_errors(self):
        candidate = mapping()
        for term in candidate["hamiltonian"]["terms"]:
            term["pauli"] = "bad"
        parameter = {"schema_version": "1.0", "model": {"name": "M", "gauge_structure": "none"},
                     "parameters": []}
        correction = {"contract_type": "qubit_mapping_correction", "hamiltonian_terms": [
            {"index": 0, "term": {"coefficient": 1, "pauli": "XX"}}]}
        with self.assertRaises(BatchValidationError) as caught:
            apply_mapping_correction(candidate, json.dumps(correction), parameter, {})
        error = caught.exception
        self.assertEqual(len(error.findings), 2)
        self.assertEqual(error.candidate["hamiltonian"]["terms"][0]["pauli"], "XX")
        correction["hamiltonian_terms"] = [
            {"index": i, "term": {"coefficient": 1, "pauli": p}}
            for i, p in ((1, "YY"), (2, "ZZ"))]
        corrected = apply_mapping_correction(error.candidate, json.dumps(correction), parameter, {})
        self.assertEqual(corrected["observable"], candidate["observable"])
        self.assertEqual(corrected["hamiltonian"]["terms"], mapping()["hamiltonian"]["terms"])

    def test_observable_metadata_and_pauli_errors_can_be_fixed_together(self):
        candidate = mapping()
        candidate["observable"].update(sample_rule="wrong order", other_rule={"keep": "unchanged"})
        candidate["hamiltonian"]["terms"][0]["pauli"] = "X X"
        parameter = {"schema_version": "1.0", "model": {"name": "M", "gauge_structure": "none"}, "parameters": []}
        correction = {"contract_type": "qubit_mapping_correction",
            "hamiltonian_terms": [{"index": 0, "term": {"coefficient": 1, "pauli": "XX"}}],
            "observable": {"sample_rule": "Act on the ket from right to left."}}
        corrected = apply_mapping_correction(candidate, json.dumps(correction), parameter, {})
        self.assertEqual(corrected["hamiltonian"], mapping()["hamiltonian"])
        self.assertEqual(corrected["observable"]["sample_rule"], correction["observable"]["sample_rule"])
        self.assertEqual(corrected["observable"]["other_rule"], candidate["observable"]["other_rule"])
        self.assertEqual(corrected["observable"]["terms"], candidate["observable"]["terms"])
        for field in ("terms", "invented_field"):
            correction["observable"] = {field: []}
            with self.assertRaisesRegex(ParameterContractError, "Unsupported observable correction fields"):
                apply_mapping_correction(candidate, json.dumps(correction), parameter, {})

    def test_saved_correction_replays_without_any_model_call(self):
        candidate = mapping()
        candidate["observable"]["sample_rule"] = "wrong"
        candidate["hamiltonian"]["terms"][0]["pauli"] = "X X"
        parameter = {"schema_version": "1.0", "model": {"name": "M", "gauge_structure": "none"}, "parameters": []}
        correction = {"contract_type": "qubit_mapping_correction",
            "hamiltonian_terms": [{"index": 0, "term": {"coefficient": 1, "pauli": "XX"}}],
            "observable": {"sample_rule": "right to left"}}
        with tempfile.TemporaryDirectory() as tmp, patch("resource_metrics.OpenAI", side_effect=AssertionError("API call")):
            path = Path(tmp, "patch.txt")
            path.write_text(json.dumps(correction))
            corrected, findings = replay_mapping_corrections(candidate, [str(path)], parameter, {})
        self.assertEqual(findings, [])
        self.assertEqual(corrected["hamiltonian"], mapping()["hamiltonian"])
        self.assertEqual(corrected["observable"]["sample_rule"], "right to left")

    def test_three_measurement_schema_errors_are_collected_together(self):
        with self.assertRaises(BatchValidationError) as caught:
            validate_observable_contract(broken_observable())
        self.assertEqual({f["object"] for f in caught.exception.findings}, {
            "measurement.ancilla_qubits", "measurement.circuit_recipe_ids", "measurement.circuit_recipes"})

    def test_malformed_parent_does_not_hide_independent_sections(self):
        candidate = observable()
        candidate["measurement"] = None
        candidate["time_evolution"] = {"required": "yes"}
        findings = contract_findings(candidate, "observable_measurement")
        self.assertEqual({f["object"] for f in findings}, {"measurement", "time_evolution.required"})

    def test_multiple_theory_and_parameter_fields_are_collected(self):
        theory = {"model": {"name": "", "gauge_structure": ""}, "definitions": []}
        with self.assertRaises(BatchValidationError) as caught:
            validate_theory_contract(theory)
        self.assertTrue({"model.name", "model.gauge_structure", "definitions"}.issubset(
            {f["object"] for f in caught.exception.findings}))
        parameter = {"schema_version": "1.0", "model": {"name": "M", "gauge_structure": "none"},
                     "parameters": [{"name": "a"}, {"name": "m"}]}
        with self.assertRaises(BatchValidationError) as caught:
            validate_parameter_contract(parameter)
        self.assertTrue(any(f["object"].startswith("parameters[0]") for f in caught.exception.findings))
        self.assertTrue(any(f["object"].startswith("parameters[1]") for f in caught.exception.findings))

    def test_one_correction_call_receives_all_findings_and_fixes_them(self):
        calls = []
        def model(*args, **kwargs):
            calls.append((args, kwargs))
            return json.dumps(observable())
        with tempfile.TemporaryDirectory() as tmp, patch("circuit_design_support.call_model_once", side_effect=model):
            raw = os.path.join(tmp, "raw.txt")
            _, corrected = repair_design_response(json.dumps(broken_observable()),
                validate_observable_contract, (), None, "test", None, "test", "system", "original instructions", raw)
            status = json.loads(Path(raw + ".repair_status.json").read_text())
        self.assertEqual(len(calls), 1)
        prompt = calls[0][0][4]
        for name in ("ancilla_qubits", "circuit_recipe_ids", "circuit_recipes"):
            self.assertIn("measurement." + name, prompt)
        self.assertEqual(corrected["measurement"], observable()["measurement"])
        self.assertEqual(status["repairs_used"], 1)
        self.assertEqual(status["status"], "validated")

    def test_remaining_and_new_errors_are_batched_on_second_attempt(self):
        initial = broken_observable()
        partial = broken_observable()
        partial["measurement"]["ancilla_qubits"] = 0
        partial["reconstruction"]["rule"] = ""
        findings = []
        responses = iter([json.dumps(partial), json.dumps(observable())])
        def repair(candidate, errors, path):
            findings.append(errors)
            return next(responses)
        parse = lambda s: extract_design_response(s, validate_observable_contract)
        validate_design_with_repair(json.dumps(initial), parse, repair)
        self.assertEqual(len(findings), 2)
        self.assertEqual({f["object"] for f in findings[1]}, {
            "measurement.circuit_recipe_ids", "measurement.circuit_recipes", "reconstruction.rule"})

    def test_corrections_are_bounded_and_valid_output_needs_no_call(self):
        parse = lambda s: extract_design_response(s, validate_observable_contract)
        calls = []
        def repair(candidate, errors, path):
            calls.append(errors)
            return candidate
        with self.assertRaises(ParameterContractError):
            validate_design_with_repair(json.dumps(broken_observable()), parse, repair)
        self.assertEqual(len(calls), 2)
        calls.clear()
        validate_design_with_repair(json.dumps(observable()), parse, repair)
        self.assertEqual(calls, [])

    def test_resume_reuses_cached_corrections_without_extra_model_call(self):
        from circuit_design_support import call_model_once
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, "raw.txt")
            Path(raw + ".repair1.txt").write_text(json.dumps(observable()))
            def repair(candidate, errors, path):
                return call_model_once("unused", None, "unused", "system", "prompt", raw_response_path=path)
            with patch("resource_metrics.OpenAI", side_effect=AssertionError("unexpected API call")):
                validate_design_with_repair(json.dumps(broken_observable()),
                    lambda s: extract_design_response(s, validate_observable_contract), repair, raw)

    def test_review_keeps_every_finding_and_its_location(self):
        findings = [{"severity": "fatal", "object": f"terms[{i}]", "message": f"error {i}"} for i in range(3)]
        decision = extract_review_decision(json.dumps({"verdict": "accept", "findings": findings}), "agent3_review")
        self.assertEqual(decision["findings"], findings)
        self.assertEqual(decision["verdict"], "needs_revision")

    def test_failed_correction_is_counted_towards_persistent_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            for attempt in (1, 2):
                record = {"automatic_revision": {"attempted": True, "policy_version": "2.0",
                    "status": "validation_failed", "revision_raw_response_path": f"raw{attempt}.txt"}}
                Path(tmp, f"Agent3_ReviewStatus_run_Attempt{attempt}.json").write_text(json.dumps(record))
            self.assertEqual(automatic_revision_count(tmp, "Agent3", "run"), 2)

    def test_adapter_static_checks_report_multiple_independent_errors(self):
        source = "def main(): pass\n# OpenAI(\n# scipy.optimize\n"
        with self.assertRaises(ValueError) as caught:
            validate_generated_adapter(source, MODE_STATE_PREPARATION)
        message = str(caught.exception)
        for expected in ("missing", "main()", "runtime responsibilities", "ParameterVector", "physical_basis"):
            self.assertIn(expected, message)

class Agent3CorrectionIntegrationTests(unittest.TestCase):
    """Exercise the real CLI correction loop with a local fake model."""
    def run_agent(self, directory, partial_second=False, envelope_error=False):
        from types import SimpleNamespace as NS
        import runpy
        from parameter_contract import normalize_parameter_contract
        initial = mapping()
        for term in initial["hamiltonian"]["terms"]:
            term["pauli"] = "bad"
        parameter = normalize_parameter_contract({
            "schema_version": "1.0", "model": {"name": "M", "gauge_structure": "none"},
            "parameters": [], "external_states": {"labels": ["phi"],
                "definitions": {"phi": "bra"}, "equivalent_groups": []}})
        lattice = {"schema_version": "1.0", "contract_type": "lattice_discretization",
            "lattice": {"geometry": "chain", "spatial_boundary_condition": "open"},
            "field_encodings": [{"sector": "fermion", "scheme": "JW", "degrees_of_freedom": 2, "truncation": "none"}],
            "definitions": [{"id": "H", "kind": "lattice_hamiltonian", "canonical_expression": "H"},
                            {"id": "O", "kind": "lattice_observable", "canonical_expression": "O"}]}
        parameter_path = Path(directory, "parameter.json")
        lattice_path = Path(directory, "lattice.json")
        parameter_path.write_text(json.dumps(parameter))
        lattice_path.write_text(json.dumps(lattice))
        def correction(indices):
            return {"contract_type": "qubit_mapping_correction", "hamiltonian_terms": [
                {"index": i, "term": mapping()["hamiltonian"]["terms"][i]} for i in indices]}
        first_patch = correction([0])
        if envelope_error:
            first_patch["observable"] = {"terms": []}
        second_indices = [0, 1, 2] if envelope_error else ([1] if partial_second else [1, 2])
        responses = iter([initial, {"verdict": "accept", "findings": []},
                          first_patch, correction(second_indices),
                          {"verdict": "accept", "findings": []}])
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return [NS(choices=[NS(delta=NS(content=json.dumps(next(responses))))])]
        fake = NS(chat=NS(completions=NS(create=create)))
        args = ["agent3_translator.py", "--parameter-contract", str(parameter_path),
                "--discretization-contract", str(lattice_path), "--output-root", directory,
                "--output-tag", "test"]
        # Compiling the optional human audit is independent of this test.
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}), \
             patch("resource_metrics.OpenAI", return_value=fake), \
             patch("sys.argv", args), \
             patch("audit_report_support.publish_audit_report", return_value={
                 "report_path": "unused", "status_path": "unused", "status": "published_unchecked"}), \
             patch("pipeline_support.write_stage_output_manifest"):
            if partial_second:
                with self.assertRaisesRegex(SystemExit, "already used 2 local revisions"):
                    runpy.run_path(str(Path(__file__).resolve().parents[1] / "workflow/agent3_translator.py"), run_name="__main__")
            else:
                runpy.run_path(str(Path(__file__).resolve().parents[1] / "workflow/agent3_translator.py"), run_name="__main__")
        return calls

    def test_cli_continues_after_invalid_partial_patch_and_preserves_valid_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_agent(tmp)
            saved = json.loads(Path(tmp, "contracts/Agent3_MappingContract_test.json").read_text())
            self.assertEqual(saved["hamiltonian"], mapping()["hamiltonian"])
            self.assertEqual(automatic_revision_count(str(Path(tmp, "audit")), "Agent3", "test"), 2)
        self.assertEqual(len(calls), 5)
        first_correction_prompt = calls[2]["messages"][-1]["content"]
        for i in range(3):
            self.assertIn(f"hamiltonian.terms[{i}].pauli", first_correction_prompt)

    def test_cli_retries_malformed_patch_envelope_within_existing_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_agent(tmp, envelope_error=True)
            saved = json.loads(Path(tmp, "contracts/Agent3_MappingContract_test.json").read_text())
            self.assertEqual(saved["hamiltonian"], mapping()["hamiltonian"])
            self.assertEqual(automatic_revision_count(str(Path(tmp, "audit")), "Agent3", "test"), 2)
        self.assertEqual(len(calls), 5)
        self.assertIn("Unsupported observable correction fields", calls[3]["messages"][-1]["content"])

    def test_cli_exhaustion_retains_each_attempt_and_all_remaining_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_agent(tmp, partial_second=True)
            self.assertEqual(len(calls), 4)
            self.assertEqual(automatic_revision_count(str(Path(tmp, "audit")), "Agent3", "test"), 2)
            records = [json.loads(p.read_text()) for p in Path(tmp, "audit").glob("Agent3_ReviewStatus_*.json")]
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["automatic_revision"]["status"] == "validation_failed" for r in records))
            self.assertFalse(Path(tmp, "contracts/Agent3_MappingContract_test.json").exists())


if __name__ == "__main__":
    unittest.main()
