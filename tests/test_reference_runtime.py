"""Independent classical runtime repair, including real SciPy dtype failures."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
from reference_runtime import run_reference, _repair_response
from pipeline_runtime import execute_pipeline, STAGES
from test_correction_paths import parameter, lattice, observable_spec


def payload(kind="scipy", converged=True):
    return {"reference_schema_version": "1.0", "method": "scipy_exact" if kind == "scipy" else "itensor_mps",
        "ground_state_energy": 0.0, "energy_variance": 0.0,
        "state_results": {"phi": {"energy": 0.0, "energy_variance": 0.0}},
        "observable_samples": [{"sample_id": "p0", "sample_values": {}, "observable_real": 0.0,
            "observable_imag": 0.0, "uncertainty_real": 0.0, "uncertainty_imag": 0.0}],
        "convergence": {"passed": converged, "details": {"residual": 0.0}}}


def source_for(result):
    return "import json,sys\n# --parameter-contract --observable-spec\njson.dump(" + repr(result) + ",open(sys.argv[-1],'w'))\n"


class ReferenceRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "audit").mkdir()
        self.args = NS(kind="scipy", executable=sys.executable, script=str(root / "reference_scipy.py"),
            output=str(root / "scipy_result.json"), parameter_contract=str(root / "parameter.json"),
            discretization_contract=str(root / "lattice.json"), observable_spec=str(root / "observable.json"),
            run_spec=None, model="offline-test", audit_directory=str(root / "audit"))
        for path, data in ((self.args.parameter_contract, parameter()),
                           (self.args.discretization_contract, lattice()), (self.args.observable_spec, observable_spec())):
            Path(path).write_text(json.dumps(data))

    def status(self):
        return json.loads(Path(self.args.audit_directory, "reference_execution", self.args.kind, "status.json").read_text())

    def test_real_complex_exprel_failure_is_repaired_and_rerun(self):
        initial = "from scipy.special import exprel\nexprel(1j)\n" + source_for(payload())
        Path(self.args.script).write_text(initial)
        calls = []
        fixed = """import numpy as np
u=np.asarray([0,1j,1e-14j],dtype=complex)
r=np.ones_like(u)
np.divide(np.expm1(u),u,out=r,where=(u!=0))
assert np.all(np.isfinite(r)) and r[0] == 1
""" + source_for(payload())
        def repair(kind, source, diagnostics, inputs, environment, model, raw):
            calls.append(diagnostics)
            self.assertIn("exprel", diagnostics)
            self.assertIn("TypeError", diagnostics)
            self.assertIn("scipy", environment)
            self.assertIn("scipy.special.exprel_signatures", environment)
            return "```python\n" + fixed + "```"
        result = run_reference(self.args, repair)
        self.assertTrue(result["convergence"]["passed"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.status()["status"], "completed")
        self.assertEqual(Path(self.args.script).read_text(), fixed)
        directory = Path(self.args.audit_directory, "reference_execution/scipy")
        self.assertEqual((directory / "original.py").read_text(), initial)
        self.assertIn("exprel", (directory / "execution_1.log").read_text())
        run_reference(self.args, Mock(side_effect=AssertionError("extra paid repair")))

    def test_unconverged_reference_is_preserved_without_model_repair(self):
        Path(self.args.script).write_text(source_for(payload(converged=False)))
        repair = Mock(side_effect=AssertionError("must not force convergence"))
        result = run_reference(self.args, repair)
        self.assertFalse(result["convergence"]["passed"])
        repair.assert_not_called()

    def test_missing_output_is_code_failure_and_stale_output_cannot_pass(self):
        Path(self.args.script).write_text("pass\n")
        Path(self.args.output).write_text(json.dumps(payload()))
        seen = []
        def repair(kind, source, diagnostics, *args):
            seen.append(diagnostics)
            return "```python\n" + source_for(payload()) + "```"
        run_reference(self.args, repair)
        self.assertIn("without writing", seen[0])
        self.assertEqual(len(self.status()["repairs"]), 1)

    def test_invalid_schema_nonfinite_value_and_wrong_grid_are_revalidated(self):
        bad = payload()
        bad["observable_samples"][0]["sample_id"] = "wrong_id"
        Path(self.args.script).write_text(source_for(bad))
        nan = payload()
        nan["observable_samples"][0]["observable_real"] = None
        responses = iter([source_for(nan), source_for(payload())])
        errors = []
        def repair(kind, source, diagnostics, *args):
            errors.append(diagnostics)
            return "```python\n" + next(responses) + "```"
        run_reference(self.args, repair)
        self.assertIn("requested IDs", errors[0])
        self.assertIn("numeric", errors[1])
        self.assertEqual(len(self.status()["repairs"]), 2)

    def test_nonfinite_result_cannot_pass_validation(self):
        bad = payload()
        bad["observable_samples"][0]["observable_real"] = float("nan")
        source = "import json,sys\njson.dump(json.loads(" + repr(json.dumps(bad)) + "),open(sys.argv[-1],'w'))\n"
        Path(self.args.script).write_text(source)
        seen = []
        def repair(kind, source, diagnostics, *args):
            seen.append(diagnostics)
            return "```python\n" + source_for(payload()) + "```"
        run_reference(self.args, repair)
        self.assertIn("must be finite", seen[0])

    def test_budget_exhaustion_persists_across_resumptions(self):
        Path(self.args.script).write_text("raise TypeError('implementation failure')\n")
        repair = Mock(return_value="invalid code envelope")
        with self.assertRaisesRegex(RuntimeError, "exhausted 2 repairs"):
            run_reference(self.args, repair)
        self.assertEqual(repair.call_count, 2)
        with self.assertRaisesRegex(RuntimeError, "exhausted 2 repairs"):
            run_reference(self.args, repair)
        self.assertEqual(repair.call_count, 2)
        self.assertEqual(len(self.status()["repairs"]), 2)
        self.assertFalse(Path(self.args.output).exists())

    def test_missing_dependency_or_interpreter_does_not_request_model_repair(self):
        Path(self.args.script).write_text("raise ModuleNotFoundError(\"No module named 'scipy'\")\n")
        repair = Mock(side_effect=AssertionError("environment is not a code patch"))
        with self.assertRaisesRegex(RuntimeError, "dependency is unavailable"):
            run_reference(self.args, repair)
        repair.assert_not_called()
        self.args.executable = str(Path(self.tmp.name, "missing_interpreter"))
        with self.assertRaises(FileNotFoundError):
            run_reference(self.args, repair)
        repair.assert_not_called()

    def test_interrupted_saved_response_is_applied_without_repeating_model_call(self):
        Path(self.args.script).write_text("raise ValueError('old failure')\n")
        directory = Path(self.args.audit_directory, "reference_execution/scipy")
        directory.mkdir(parents=True)
        raw = directory / "repair_1.txt"
        raw.write_text("```python\n" + source_for(payload()) + "```")
        (directory / "status.json").write_text(json.dumps({"repairs": [{"attempt": 1,
            "status": "requested", "raw_response_path": str(raw)}]}))
        run_reference(self.args, Mock(side_effect=AssertionError("cached response already paid")))
        self.assertEqual(len(self.status()["repairs"]), 1)
        self.assertEqual(self.status()["repairs"][0]["status"], "applied")

    def test_itensor_signature_failure_uses_same_repair_budget_and_output_checks(self):
        self.args.kind = "itensor"
        self.args.script = str(Path(self.tmp.name, "reference_itensor.jl"))
        Path(self.args.script).write_text("value=inner(psi',H,H,psi)\n")
        def execute(executable, script, output, parameter_path, observable_path, log_path):
            Path(output).write_text(json.dumps(payload("itensor")))
            Path(log_path).write_text("mock Julia program completed\n")
        repair = Mock(return_value="```julia\nvalue = inner(H,psi,H,psi)\n```")
        with patch("reference_runtime._run_program", side_effect=execute), patch("reference_runtime._environment", return_value={"julia": "offline-test"}):
            result = run_reference(self.args, repair)
        self.assertEqual(result["method"], "itensor_mps")
        self.assertEqual(repair.call_count, 1)
        self.assertIn("bra-first", repair.call_args.args[2])
        self.assertEqual(self.status()["status"], "completed")

    def test_repair_prompt_has_only_classical_context_and_attributes_usage_to_original_agent(self):
        from agent678_test_crosscheck import _load_inputs
        inputs = _load_inputs(self.args)
        Path(self.tmp.name, "measurement_result.json").write_text("QUANTUM_SECRET_NOT_ALLOWED")
        calls = []
        def call(system, prompt):
            calls.append((system, prompt, os.environ.get("JIANMU_METRICS_STAGE")))
            return "```python\npass\n```"
        with patch("reference_runtime.ModelAgent", return_value=NS(call_once=call)), \
             patch.dict(os.environ, {"JIANMU_METRICS_STAGE": "scipy_reference"}):
            _repair_response("scipy", "original source", "TypeError: bad signature", inputs,
                             {"scipy": "test"}, "test", str(Path(self.tmp.name, "raw.txt")))
            self.assertEqual(os.environ["JIANMU_METRICS_STAGE"], "scipy_reference")
        self.assertEqual(calls[0][2], "agent6")
        self.assertNotIn("QUANTUM_SECRET_NOT_ALLOWED", calls[0][1])
        self.assertIn("Do not remove", calls[0][1])
        self.assertIn("force convergence.passed=true", calls[0][1])


class ReferenceCommandTests(unittest.TestCase):
    def test_controller_routes_both_references_through_shared_runtime(self):
        from pipeline_runtime import _known_output_command
        with tempfile.TemporaryDirectory() as tmp:
            root = str(Path(__file__).resolve().parents[1] / "workflow")
            manifest = {"project_root": root, "run_directory": tmp, "artifacts": {}}
            for name in ("scipy_script", "itensor_script", "agent2_discretization_contract",
                         "agent2_parameter_contract", "agent1_observable", "run_spec"):
                path = Path(tmp, name)
                path.write_text("{}")
                manifest["artifacts"][name] = {"path": str(path)}
            config = {"python_executable": sys.executable, "julia_executable": "julia", "model_name": "test"}
            with patch("pipeline_runtime._execution_config", return_value=config):
                for kind in ("scipy", "itensor"):
                    command, outputs = _known_output_command(kind + "_reference", manifest)
                    self.assertEqual(Path(command[1]).name, "reference_runtime.py")
                    self.assertEqual(command[command.index("--kind") + 1], kind)
                    self.assertNotIn("--vqe-result", command)
                    self.assertNotIn("--measurement", command)
                    self.assertIn(kind + "_reference", outputs)


class EarlyReferenceSchedulingTests(unittest.TestCase):
    def run_pipeline(self, through, fail_reference=False, completed=()):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {"run_directory": tmp, "stages": {s: {"status": "completed" if s in completed else "pending"} for s in STAGES}}
            executed = []
            def stage(name, manifest, path, **kwargs):
                if manifest["stages"][name]["status"] == "completed":
                    return
                executed.append(name)
                if fail_reference and name == "scipy_reference":
                    raise RuntimeError("bounded reference repair exhausted")
                manifest["stages"][name]["status"] = "completed"
            with patch("pipeline_runtime._verify_inputs"), patch("pipeline_runtime._materialize_approved_program_reuse"), \
                 patch("pipeline_runtime._complete_ansatz_search"), patch("pipeline_runtime._run_hardware_validation"), \
                 patch("pipeline_runtime._save"), patch("pipeline_runtime._run_stage", side_effect=stage):
                if fail_reference:
                    with self.assertRaises(RuntimeError):
                        execute_pipeline(manifest, "unused", through)
                else:
                    execute_pipeline(manifest, "unused", through)
            return executed

    def test_full_run_executes_both_classical_programs_before_measurement(self):
        stages = self.run_pipeline("crosscheck")
        for name in ("scipy_reference", "itensor_reference"):
            self.assertLess(stages.index(name), stages.index("measurement"))
            self.assertEqual(stages.count(name), 1)

    def test_short_run_does_not_create_unrequested_reference_calls(self):
        stages = self.run_pipeline("measurement")
        self.assertNotIn("agent6", stages)
        self.assertNotIn("agent7", stages)

    def test_reference_failure_prevents_measurement_and_resume_skips_completed_work(self):
        stages = self.run_pipeline("crosscheck", fail_reference=True)
        self.assertNotIn("measurement", stages)
        completed = STAGES[:STAGES.index("measurement") + 1] + ("agent6",)
        resumed = self.run_pipeline("scipy_reference", completed=completed)
        self.assertEqual(resumed, ["scipy_reference"])


if __name__ == "__main__":
    unittest.main()
