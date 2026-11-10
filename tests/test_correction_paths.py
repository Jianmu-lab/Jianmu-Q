"""Regression coverage for partial patches and every repair entry point."""
import copy
import json
import logging
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
from agent1_formulation import extract_theory_response
from agent2_Discretization import apply_agent2_correction, _merge_entries_by_key
from agent5_test_slim_qiskit import (
    QiskitAdapterAgent, generate_validated_adapter, validate_generated_adapter,
    extract_single_python_block, smoke_test_adapter, MODE_OBSERVABLE, MODE_STATE_PREPARATION,
)
from batch_validation import BatchValidationError
from circuit_design_support import validate_observable_contract, validate_state_preparation_contract
from parameter_contract import ParameterContractError
from test_batch_review import observable, mapping


def theory():
    return {"schema_version": "1.0", "contract_type": "continuum_theory",
        "model": {"name": "M", "gauge_structure": "none"},
        "external_states": {"labels": ["phi"], "definitions": {"phi": "bra"}, "equivalent_groups": []},
        "definitions": [{"id": "H", "kind": "hamiltonian", "canonical_expression": "H", "metadata": {"keep": True}},
                        {"id": "O", "kind": "observable", "canonical_expression": "O"}],
        "symmetries": [{"id": "Q", "operator": "Q", "details": {"keep": 1, "change": 0}}],
        "resolved_conventions": {"metric": {"signature": "mostly_minus", "keep": "yes"}}}


def parameter():
    return {"schema_version": "1.0", "model": {"name": "M", "gauge_structure": "none"},
        "external_states": theory()["external_states"],
        "parameters": [{"name": "a", "selected_value": 1.0, "type": "real", "required_for_run": True}],
        "constraints": [], "validation_obligations": []}


def lattice():
    return {"schema_version": "1.0", "contract_type": "lattice_discretization",
        "lattice": {"geometry": "chain", "spatial_boundary_condition": "open", "settings": {"a": 1, "keep": 2}},
        "field_encodings": [{"sector": "fermion", "scheme": "JW", "degrees_of_freedom": 2, "truncation": "none"}],
        "definitions": [{"id": "H", "kind": "lattice_hamiltonian", "canonical_expression": "H"},
                        {"id": "O", "kind": "lattice_observable", "canonical_expression": "O"}]}


def observable_spec():
    return {"observable_schema_version": "1.0", "name": "O", "expression": "O", "ordering": "as_written",
        "insertions": [{"id": "o", "operator": "O", "position": 0}], "requested_components": ["real"],
        "sampling": {"mode": "explicit_points", "points": [{"sample_id": "p0", "values": {}}]}}


class PartialCorrectionTests(unittest.TestCase):
    def test_agent1_preserves_omitted_fields_and_nested_siblings(self):
        original = theory()
        correction = {"contract_type": "continuum_theory",
            "definitions": [{"id": "H", "canonical_expression": "new H"}],
            "symmetries": [{"id": "Q", "details": {"change": 1}}],
            "resolved_conventions": {"metric": {"signature": "mostly_plus"}}}
        _, fixed = extract_theory_response(json.dumps(correction), "M", {}, None, None,
            base_contract=original, external_states={"phi": "bra"})
        self.assertEqual(fixed["definitions"][0]["kind"], "hamiltonian")
        self.assertEqual(fixed["definitions"][0]["metadata"], {"keep": True})
        self.assertEqual(fixed["definitions"][0]["canonical_expression"], "new H")
        self.assertEqual(fixed["symmetries"][0], {"id": "Q", "operator": "Q", "details": {"keep": 1, "change": 1}})
        self.assertEqual(fixed["resolved_conventions"]["metric"]["keep"], "yes")
        self.assertEqual(original, theory())

    def test_agent2_preserves_fields_and_rebinds_immutable_inputs(self):
        correction = {"parameter_contract": {"parameters": [{"name": "a", "selected_value": 999}]},
            "discretization_contract": {"definitions": [{"id": "H", "canonical_expression": "new H"}],
                "lattice": {"settings": {"a": 3}}}}
        fixed_parameter, fixed_lattice = apply_agent2_correction(json.dumps(correction), parameter(), lattice(), theory(),
            {"user_input": {"parameters": {"a": 1.0}, "external_states": {"phi": "bra"}}})
        self.assertEqual(fixed_parameter["parameters"][0]["selected_value"], 1.0)
        self.assertEqual(fixed_lattice["definitions"][0]["kind"], "lattice_hamiltonian")
        self.assertEqual(fixed_lattice["lattice"]["settings"], {"a": 3, "keep": 2})

    def test_agent2_collects_errors_from_both_contracts(self):
        correction = {"parameter_contract": {"model": {"gauge_structure": ""}},
            "discretization_contract": {"lattice": {"geometry": "", "spatial_boundary_condition": ""}}}
        with self.assertRaises(BatchValidationError) as caught:
            apply_agent2_correction(json.dumps(correction), parameter(), lattice(), theory(),
                {"user_input": {"parameters": {}, "external_states": {"phi": "bra"}}})
        message = str(caught.exception)
        for field in ("gauge_structure", "geometry", "spatial_boundary_condition"):
            self.assertIn(field, message)

    def test_ambiguous_patch_cannot_overwrite_wrong_discretization(self):
        base = [{"sector": "fermion", "scheme": "A", "settings": {}},
                {"sector": "fermion", "scheme": "B", "settings": {}}]
        with self.assertRaisesRegex(ParameterContractError, "ambiguous"):
            _merge_entries_by_key(base, [{"sector": "fermion", "settings": {"n": 2}}], ("sector", "scheme"))
        fixed = _merge_entries_by_key(base, [{"sector": "fermion", "scheme": "B", "settings": {"n": 2}}], ("sector", "scheme"))
        self.assertEqual(fixed[0], base[0])
        self.assertEqual(fixed[1]["settings"], {"n": 2})


class Agent1ReviewRetryTests(unittest.TestCase):
    def invoke(self, directory, contents, fail=False):
        # The CLI receives a deterministic RunSpec, while the real reviewer and
        # extraction/validation paths run against a fake streaming provider.
        spec = {"user_input": {"parameters": {}, "model": "M", "observable": observable_spec(),
                "external_states": {"phi": "bra"}}}
        iterator = iter(contents)
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return [NS(choices=[NS(delta=NS(content=next(iterator)))])]
        client = NS(chat=NS(completions=NS(create=create)))
        args = ["agent1_formulation.py", "--run-spec", "unused", "--output-root", directory, "--output-tag", "test"]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}), \
             patch("resource_metrics.OpenAI", return_value=client), patch("sys.argv", args), \
             patch("run_spec.load_run_spec", return_value=spec), \
             patch("audit_report_support.publish_audit_report", return_value={"report_path": "unused", "status_path": "unused", "status": "published_unchecked"}), \
             patch("pipeline_support.write_stage_output_manifest"):
            path = str(Path(__file__).resolve().parents[1] / "workflow/agent1_formulation.py")
            if fail:
                with self.assertRaisesRegex(SystemExit, "correction budget exhausted"):
                    runpy.run_path(path, run_name="__main__")
            else:
                runpy.run_path(path, run_name="__main__")
        return calls

    def test_invalid_review_gets_consolidated_retry_and_resume_has_no_api_calls(self):
        invalid = json.dumps({"contract_type": "continuum_theory", "definitions": [{"id": "H", "canonical_expression": ""}, {"id": "O", "canonical_expression": ""}]})
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.invoke(tmp, [json.dumps(theory()), invalid, json.dumps({"contract_type": "continuum_theory"})])
            self.assertEqual(len(calls), 3)
            prompt = calls[-1]["messages"][-1]["content"]
            self.assertIn("definitions[0].canonical_expression", prompt)
            self.assertIn("definitions[1].canonical_expression", prompt)
            self.assertEqual(self.invoke(tmp, []), [])
            saved = json.loads(Path(tmp, "contracts/Agent1_TheoryContract_test.json").read_text())
            self.assertEqual(saved["definitions"][0]["kind"], "hamiltonian")

    def test_invalid_reviews_stop_at_budget_and_keep_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.invoke(tmp, [json.dumps(theory()), "bad response", "bad response"], fail=True)
            self.assertEqual(len(calls), 3)
            self.assertEqual(self.invoke(tmp, [], fail=True), [])
            self.assertEqual(len(list(Path(tmp, "audit").glob("Agent1_ReviewStatus_*.json"))), 2)


class Agent5RepairEntryTests(unittest.TestCase):
    def agent(self, responses):
        agent = QiskitAdapterAgent.__new__(QiskitAdapterAgent)
        agent.model_name, agent.raw_response_path = "offline-test", None
        agent.logger = logging.getLogger("offline-test")
        responses = iter(responses)
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return [NS(choices=[NS(delta=NS(content=next(responses)))])]
        agent.client = NS(chat=NS(completions=NS(create=create)))
        return agent, calls

    def test_syntax_static_and_build_failures_share_one_bounded_cached_entry(self):
        sources = ("def broken(:", "def unrelated(): pass", "valid source")
        agent, calls = self.agent(sources)
        feedback = []
        def generate():
            return agent._call_model_once("system", "generate")
        def repair(candidate, errors):
            feedback.append(errors)
            return agent._call_model_once("system", errors)
        def validate(source):
            compile(source if source != "valid source" else "pass", "candidate", "exec")
            if source != "valid source":
                validate_generated_adapter(source, MODE_OBSERVABLE)
        with tempfile.TemporaryDirectory() as tmp:
            raw = str(Path(tmp, "raw.txt"))
            self.assertEqual(generate_validated_adapter(generate, repair, validate, agent, raw), "valid source")
            self.assertEqual(len(calls), 3)
            self.assertIn("SyntaxError", feedback[0])
            self.assertIn("missing", feedback[1])
            self.assertEqual(generate_validated_adapter(generate, repair, validate, agent, raw), "valid source")
            self.assertEqual(len(calls), 3)
            self.assertEqual(json.loads(Path(raw + ".repair_status.json").read_text())["repairs_used"], 2)
        self.assertIsNone(agent.raw_response_path)

    def test_smoke_failure_repairs_in_both_modes(self):
        for mode in (MODE_OBSERVABLE, MODE_STATE_PREPARATION):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                agent, calls = self.agent(["bad build", "good build"])
                def call():
                    return agent._call_model_once("system", "prompt")
                def validate(source):
                    if source == "bad build":
                        raise ValueError("physical smoke test failed for " + mode)
                fixed = generate_validated_adapter(call, lambda candidate, errors: call(), validate, agent, str(Path(tmp, "raw.txt")))
                self.assertEqual(fixed, "good build")
                self.assertEqual(len(calls), 2)

    def test_real_observable_translation_repairs_static_failure_and_passes_smoke(self):
        good = """from qiskit import QuantumCircuit
OBSERVABLE_SPECIFICATION = {}
def configure_runtime(parameter_contract, observable_specification):
    pass
def build_observable_measurements(states, trotter_steps, sample_values):
    return [{'recipe_id':'r', 'component':'real', 'circuit':QuantumCircuit(2), 'readout_pauli':'II'}]
def reconstruct_observable(expectations, sample_values):
    return 0j
"""
        agent, calls = self.agent(["```python\ndef unrelated(): pass\n```", "```python\n" + good + "```"])
        spec = observable_spec()
        with tempfile.TemporaryDirectory() as tmp, patch("agent5_test_slim_qiskit.qiskit_environment_summary", return_value="offline Qiskit"):
            path = str(Path(tmp, "adapter.py"))
            def generate():
                return agent.translate_observable(mapping(), parameter(), observable(), spec)
            def repair(candidate, errors):
                return agent.repair_observable(candidate, errors, mapping(), parameter(), observable(), spec)
            def validate(source):
                validate_generated_adapter(source, MODE_OBSERVABLE)
                Path(path).write_text(source)
                smoke_test_adapter(path, MODE_OBSERVABLE, mapping(), parameter(), observable(), spec)
            result = generate_validated_adapter(generate, repair, validate, agent, str(Path(tmp, "raw.txt")))
            self.assertIn("OBSERVABLE_CONTRACT", result)
            self.assertEqual(len(calls), 2)
            self.assertIn("missing", calls[1]["messages"][-1]["content"])

    def test_model_transport_error_and_reused_program_do_not_trigger_paid_repair(self):
        repair = unittest.mock.Mock()
        with tempfile.TemporaryDirectory() as tmp:
            def fail():
                raise RuntimeError("transport unavailable")
            with self.assertRaisesRegex(RuntimeError, "transport"):
                generate_validated_adapter(fail, repair, lambda source: None, NS(raw_response_path=None), str(Path(tmp, "raw.txt")))
            repair.assert_not_called()
            with self.assertRaisesRegex(ValueError, "bad reuse"):
                generate_validated_adapter(lambda: "reused", None,
                    lambda source: (_ for _ in ()).throw(ValueError("bad reuse")), None, str(Path(tmp, "reuse.txt")))

    def test_exhaustion_cannot_spend_new_calls_after_resume(self):
        agent, calls = self.agent(["bad", "bad", "bad"])
        def call():
            return agent._call_model_once("system", "prompt")
        def validate(source):
            raise ValueError("all remaining errors")
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "all remaining errors"):
                    generate_validated_adapter(call, lambda candidate, errors: call(), validate, agent, str(Path(tmp, "raw.txt")))
            self.assertEqual(len(calls), 3)

    def test_smoke_reads_current_source_even_with_same_size_and_timestamp(self):
        source = '''from qiskit import QuantumCircuit
OBSERVABLE_SPECIFICATION = {}
def build_observable_measurements(states, steps, sample):
    return [{'recipe_id':'r', 'circuit':QuantumCircuit(2)}]
def reconstruct_observable(expectations, sample):
    return int('x')
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "adapter.py")
            path.write_text(source)
            original_time = path.stat().st_mtime
            # Seed the exact bytecode cache that used to hide same-second fixes.
            import py_compile
            py_compile.compile(str(path))
            with self.assertRaises(ValueError):
                smoke_test_adapter(str(path), MODE_OBSERVABLE, mapping(), parameter(), observable(), observable_spec())
            path.write_text(source.replace("int('x')", "int('0')"))
            os.utime(path, (original_time, original_time))
            smoke_test_adapter(str(path), MODE_OBSERVABLE, mapping(), parameter(), observable(), observable_spec())


class BatchRelationshipTests(unittest.TestCase):
    def test_recipe_order_components_and_reconstruction_errors_are_batched(self):
        candidate = observable()
        candidate["measurement"]["circuit_recipe_ids"] = ["wrong", "wrong"]
        candidate["measurement"]["circuit_recipes"][0]["component"] = "invalid"
        candidate["reconstruction"].update(output_components=["imag"], terms=[])
        with self.assertRaises(BatchValidationError) as caught:
            validate_observable_contract(candidate)
        objects = {f["object"] for f in caught.exception.findings}
        self.assertTrue({"measurement.circuit_recipe_ids", "measurement.circuit_recipes",
            "measurement.circuit_recipes[0].component", "reconstruction.output_components", "reconstruction.terms"} <= objects)

    def test_state_recipe_and_sector_requirements_are_batched(self):
        candidate = {"schema_version": "1.1", "contract_type": "state_preparation", "state_labels": ["phi"],
            "ansatz": {"family_id": "test", "depth_extension_rule": "repeat", "parameter_order_rule": "ordered", "reference_state_rule": "zero",
                "recommended_test_depths": [1], "physical_sector": {"required": False, "preserved_exactly": False, "rule": "all"},
                "reference_states": {"wrong": {"basis_state": "", "operations": "bad"}}, "layer_operations": [{}]},
            "adapter_interface": {"unitary": True, "supports_inverse": False}}
        with self.assertRaises(BatchValidationError) as caught:
            validate_state_preparation_contract(candidate)
        objects = {f["object"] for f in caught.exception.findings}
        self.assertTrue({"ansatz.reference_states", "ansatz.reference_states.wrong.basis_state",
            "ansatz.reference_states.wrong.operations", "ansatz.layer_operations[0].operation", "adapter_interface"} <= objects)


if __name__ == "__main__":
    unittest.main()
