"""Execute independent classical references with at most two audited repairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

from agent678_test_crosscheck import (
    ModelAgent, _load_inputs, _reference_common_prompt, extract_single_code_block,
    validate_itensor_reference_source,
)
from crosscheck_runtime import validate_reference, CrosscheckRuntimeError
from observable_specification import expand_observable_samples, resolve_observable_sampling
from parameter_contract import parameter_contract_digest
from pipeline_support import atomic_json_write
from resource_metrics import STAGE_ENV
from review_protocol import BATCH_REVIEW_RULES

MAX_REPAIRS = 2
METHODS = {"scipy": "scipy_exact", "itensor": "itensor_mps"}


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _write(path, source):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(source.rstrip() + "\n")
    os.replace(temporary, path)


def _environment(kind, executable):
    evidence = {"platform": platform.platform(), "executable": executable}
    if kind == "scipy":
        import numpy
        import scipy
        evidence.update(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__)
        # A concrete supported-signature diagnostic, not a proposed physics fix.
        from scipy.special import exprel
        evidence["scipy.special.exprel_signatures"] = exprel.types
    else:
        try:
            code = ('using ITensors, ITensorMPS, JSON3; println("Julia ", VERSION); '
                    'for m in (ITensors, ITensorMPS, JSON3); println(nameof(m), " ", Base.pkgversion(m)); end')
            probe = subprocess.run([executable, "--startup-file=no", "-e", code],
                                   capture_output=True, text=True, timeout=30)
            evidence["julia_and_packages"] = (probe.stdout + probe.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            evidence["julia"] = type(error).__name__
    return evidence


def _repair_response(kind, source, diagnostics, inputs, environment, model, raw_path):
    # Cache before parsing, including malformed responses. A restart cannot turn
    # an invalid response into an unbounded stream of additional paid calls.
    if os.path.isfile(raw_path):
        return _read(raw_path)
    prompt = _reference_common_prompt(*inputs) + "\n\n" + BATCH_REVIEW_RULES + "\n" + (
        "Repair this independent classical reference program's implementation errors. "
        "Preserve its numerical method, physical definitions, external states, sampling "
        "assignments, signs, operator ordering, constraints and tolerances. Do not remove "
        "a failing physical check, suppress errors, replace the requested calculation, "
        "invent numerical results or force convergence.passed=true. A valid unconverged "
        "result must remain unconverged. No quantum, VQE, measurement, hardware, cross-check "
        "or other-reference result is supplied or may be read. Fix all known related errors "
        "together; check function signatures and real/complex dtype support. If the requested "
        "method is genuinely unsupported, retain an explicit failure. Return exactly one "
        f"fenced {'python' if kind == 'scipy' else 'julia'} block containing the complete repaired "
        "standalone program with the original CLI and reference JSON interface.\n"
        f"The reference method field must be `{METHODS[kind]}`. "
        + ("Use exact finite-size SciPy calculations; do not substitute an approximate method.\n"
           if kind == "scipy" else "Obtain requested states with an actual MPS/tensor-network solver; do not diagonalize a dense Hamiltonian and wrap its eigenvectors as MPS.\n")
        + "CURRENT SOURCE:\n" + source + "\nFULL DIAGNOSTICS:\n" + diagnostics
        + "\nLOCAL ENVIRONMENT:\n" + json.dumps(environment, ensure_ascii=False, indent=2)
    )
    previous = os.environ.get(STAGE_ENV)
    os.environ[STAGE_ENV] = "agent6" if kind == "scipy" else "agent7"
    try:
        agent = ModelAgent("Agent6_Repair" if kind == "scipy" else "Agent7_Repair", model)
        response = agent.call_once("Repair only the independent classical implementation, preserving approved physics.", prompt)
    finally:
        if previous is None:
            os.environ.pop(STAGE_ENV, None)
        else:
            os.environ[STAGE_ENV] = previous
    _write(raw_path, response)
    return response


def _validate_source(source, kind):
    if kind == "scipy":
        compile(source, "reference_scipy.py", "exec")
    else:
        validate_itensor_reference_source(source)


def _run_program(executable, script, output, parameter_path, observable_path, log_path):
    command = [executable, script]
    source = _read(script)
    if "--parameter-contract" in source and "--observable-spec" in source:
        command += ["--parameter-contract", parameter_path, "--observable-spec", observable_path]
    command += ["--output", output]
    with open(log_path, "w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            returncode = process.wait()
    if returncode:
        raise RuntimeError("Reference process exited with code {}.\n{}".format(returncode, _read(log_path)))


def _validate_output(path, kind, parameter, observable):
    if not os.path.isfile(path):
        raise CrosscheckRuntimeError("Reference exited without writing its requested JSON output.")
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise CrosscheckRuntimeError("Reference output must be a JSON object.")
    validated = validate_reference(value, METHODS[kind], parameter_contract_digest(parameter))
    expected = expand_observable_samples(resolve_observable_sampling(observable, parameter))
    actual_grid = {v["sample_id"]: v["sample_values"] for v in validated["observable_samples"]}
    expected_grid = {v["sample_id"]: v["values"] for v in expected}
    if actual_grid != expected_grid:
        raise CrosscheckRuntimeError("Reference samples must exactly match the requested IDs and assignments.")
    # False convergence is valid evidence. Numerical acceptance stays with the
    # existing cross-check; no attempt is made to 'repair' a scientific verdict.
    return value


def _environment_failure(diagnostics):
    return any(marker in diagnostics for marker in (
        "No module named 'numpy'", "No module named 'scipy'",
        "Package ITensors not found", "Package ITensorMPS not found", "Package JSON3 not found",
    ))


def run_reference(args, repair_call=None):
    inputs = _load_inputs(args)  # Only lattice, parameters, observable, conventions.
    _, parameter, observable, _ = inputs
    directory = os.path.join(args.audit_directory, "reference_execution", args.kind)
    os.makedirs(directory, exist_ok=True)
    status_path = os.path.join(directory, "status.json")
    state = json.loads(_read(status_path)) if os.path.isfile(status_path) else {"repairs": []}
    original = os.path.join(directory, "original" + (".py" if args.kind == "scipy" else ".jl"))
    if not os.path.exists(original):
        shutil.copyfile(args.script, original)
    pending = None
    environment = None
    previous_response = ""
    if state["repairs"]:
        last_raw = state["repairs"][-1]["raw_response_path"]
        if os.path.isfile(last_raw):
            previous_response = _read(last_raw)
    # A reserved attempt may have been interrupted after its API response was
    # saved but before its source was applied. Replay it without spending again.
    if state["repairs"] and state["repairs"][-1]["status"] == "requested":
        last = state["repairs"][-1]
        if os.path.isfile(last["raw_response_path"]):
            previous_response = _read(last["raw_response_path"])
            try:
                source = extract_single_code_block(previous_response, "python" if args.kind == "scipy" else "julia")
                _validate_source(source, args.kind)
                _write(args.script, source)
                last["status"] = "applied"
            except (ValueError, SyntaxError) as error:
                last["status"] = "invalid_response"
                pending = str(error)
            atomic_json_write(status_path, state)
    while True:
        if pending is None:
            execution = 1
            while os.path.exists(os.path.join(directory, f"execution_{execution}.log")):
                execution += 1
            log_path = os.path.join(directory, f"execution_{execution}.log")
            result_path = os.path.join(directory, f"result_{execution}.json")
            # A crash can leave a partial file; it must never count as a fresh result.
            if os.path.exists(result_path):
                os.remove(result_path)
            shutil.copyfile(args.script, os.path.join(directory, f"source_{execution}" + (".py" if args.kind == "scipy" else ".jl")))
            try:
                _validate_source(_read(args.script), args.kind)
                _run_program(args.executable, args.script, result_path, args.parameter_contract, args.observable_spec, log_path)
                result = _validate_output(result_path, args.kind, parameter, observable)
            except OSError as error:
                # Missing interpreter/files are an environment problem, not an
                # invitation to rewrite the physics with a different dependency.
                state.update(status="environment_failed", error=str(error))
                atomic_json_write(status_path, state)
                raise
            except Exception as error:
                pending = "{}: {}".format(type(error).__name__, error)
                if not os.path.isfile(log_path):
                    _write(log_path, pending)
            else:
                atomic_json_write(args.output, result)
                state.update(status="completed", error=None, result=args.output,
                             source_sha256=hashlib.sha256(_read(args.script).encode()).hexdigest())
                atomic_json_write(status_path, state)
                print(f"{args.kind} reference completed; repairs used: {len(state['repairs'])}.", flush=True)
                return result
        state.update(status="failed", error=pending)
        atomic_json_write(status_path, state)
        if _environment_failure(pending):
            raise RuntimeError("Reference dependency is unavailable; no model repair requested.\n" + pending)
        if len(state["repairs"]) >= MAX_REPAIRS:
            raise RuntimeError(f"{args.kind} reference exhausted {MAX_REPAIRS} repairs. Inspect {status_path}.\n{pending}")
        number = len(state["repairs"]) + 1
        raw_path = os.path.join(directory, f"repair_{number}.txt")
        record = {"attempt": number, "status": "requested", "raw_response_path": raw_path,
                  "diagnostics": pending}
        state["repairs"].append(record)
        atomic_json_write(status_path, state)  # Reserve budget before any API call.
        print(f"[{args.kind} repair {number}/{MAX_REPAIRS}] {pending.splitlines()[0]}", flush=True)
        if environment is None:
            environment = _environment(args.kind, args.executable)
            atomic_json_write(os.path.join(directory, "environment.json"), environment)
        response = (repair_call or _repair_response)(
            args.kind, _read(args.script), pending + ("\nPrevious failed repair response:\n" + previous_response if previous_response else ""),
            inputs, environment, args.model, raw_path,
        )
        if not os.path.exists(raw_path):
            _write(raw_path, response)
        previous_response = response
        try:
            source = extract_single_code_block(response, "python" if args.kind == "scipy" else "julia")
            _validate_source(source, args.kind)
            _write(args.script, source)
            record["status"] = "applied"
            pending = None
        except (ValueError, SyntaxError) as error:
            record["status"] = "invalid_response"
            pending = "{}: {}".format(type(error).__name__, error)
        atomic_json_write(status_path, state)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=METHODS, required=True)
    for name in ("script", "executable", "output", "parameter-contract", "discretization-contract", "observable-spec", "audit-directory", "model"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--run-spec")
    return parser.parse_args()


if __name__ == "__main__":
    run_reference(parse_arguments())
