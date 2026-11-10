"""Verify physics and supplementary token snapshots without LLM/hardware calls."""
from pathlib import Path
import hashlib
import json


def main():
    root = Path(__file__).resolve().parent
    expected = {"njl", "schwinger", "z2", "token_usage"}
    actual = {p.name for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    if actual != expected:
        raise SystemExit(f"Expected exactly {sorted(expected)}, found {sorted(actual)}")
    supplementary = root / "token_usage"
    rows = json.loads((supplementary / "token_usage_summary.json").read_text())
    expected_supplementary = {
        "njl_token_usage_gpt6_sol_20261025T171529Z_2c7c3494",
        "schwinger_token_usage_gpt6_sol_20261026T052115Z_7ce571e4",
        "z2_token_usage_gpt6_sol_20261027T072159Z_0adb4dce",
    }
    if {p.name for p in supplementary.iterdir() if p.is_dir()} != expected_supplementary:
        raise SystemExit("Supplementary token snapshot directories differ from the expected runs")
    if len(rows) != 3 or {Path(row["archive_directory"]).name for row in rows} != expected_supplementary:
        raise SystemExit("Token summary does not cover exactly the three supplementary runs")
    directories = [root / name for name in sorted(expected - {"token_usage"})]
    directories += [supplementary / name for name in sorted(expected_supplementary)]
    for directory in directories:
        name = str(directory.relative_to(root))
        provenance = json.loads((directory / "provenance.json").read_text())
        for relative, checksum in provenance["sha256"].items():
            path = directory / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise SystemExit(f"Missing or changed snapshot artifact: {name}/{relative}")
            if path.suffix == ".json":
                json.loads(path.read_text())
        scipy = json.loads((directory / "references/scipy_reference.json").read_text())
        itensor = json.loads((directory / "references/itensor_reference.json").read_text())
        measurement = json.loads((directory / "runtime/measurement_result.json").read_text())
        sample_sets = []
        for label, record in (("SciPy", scipy), ("ITensor", itensor)):
            samples = record["observable_samples"]
            ids = [sample["sample_id"] for sample in samples]
            if len(ids) != len(set(ids)):
                raise SystemExit(f"Duplicate {label} sample ID in {name}")
            sample_sets.append(set(ids))
        if sample_sets[0] != sample_sets[1]:
            raise SystemExit(f"Classical reference sample coverage differs in {name}")
        verdict = json.loads((directory / "analysis/crosscheck_result.json").read_text())["status"]
        if directory.parent == supplementary:
            summary = json.loads((directory / "token_usage_summary.json").read_text())
            usage = json.loads((directory / "audit/resource_usage.json").read_text())
            if summary not in rows:
                raise SystemExit(f"Token summary differs from collection summary: {name}")
            for key in usage["totals"]:
                if summary.get(key) != usage["totals"][key]:
                    raise SystemExit(f"Resource total mismatch: {name}/{key}")
            calls = sum(stage.get("llm_calls", 0) for stage in usage["stages"].values())
            if calls != summary["llm_calls"]:
                raise SystemExit(f"LLM call count mismatch: {name}")
        print(f"{name}: {len(provenance['sha256'])} artifacts verified; "
              f"{len(sample_sets[0])} reference samples; cross-check={verdict}")


if __name__ == "__main__":
    main()
