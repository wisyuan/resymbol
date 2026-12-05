"""Repeat the frozen P7/P8/P9 diagnostics and independently rescore the P16 archive."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORE = ROOT / "core"
sys.path.insert(0, str(CORE))

from blind_acceptance import acceptance_by_world
from verify_gate import check
from verify_equation_mismatch import validate_results
from verify_gate_v2 import evidence_digest, protocol

RECEIPT = HERE / "phase2_regression.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(*command, cwd=ROOT, extra_env=None):
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="")
    environment.update(extra_env or {})
    result = subprocess.run(command, cwd=cwd, env=environment, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def compare(actual, expected, path="result"):
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), f"different keys at {path}")
        for key in expected:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        check(len(actual) == len(expected), f"different vector length at {path}")
        for i, (value, ref) in enumerate(zip(actual, expected, strict=True)):
            compare(value, ref, f"{path}[{i}]")
    elif isinstance(expected, float):
        check(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=2e-12), f"changed value at {path}")
    else:
        check(actual == expected, f"different value at {path}")


def source_revision(commit):
    # Compare P16 and all actually executed Phase II source trees with the pinned revision.
    source_paths = [
        "proof/core", "proof/calibration_v2", "proof/interface", "proof/equations",
        "proof/branches", "proof/acceptance_v2.json",
    ]
    run("git", "diff", "--no-ext-diff", "--exit-code", commit, "--", *source_paths, cwd=ROOT.parent)


def diagnostic_regression(tmp, seeds):
    # blind_selftest uses an isolated temporary candidate. The development output
    # and the recalibration are redirected away from every archived Phase II file.
    blind = json.loads(run(sys.executable, str(CORE / "blind_selftest.py")))
    dev_file = tmp / "fixtures.json"
    run(sys.executable, str(CORE / "protocol_fixtures.py"),
        extra_env={"RESYMBOL_PROTOCOL_DEV_OUTPUT": str(dev_file), "RESYMBOL_RUN_ID": "phase3-regression"})
    dev = read(dev_file)
    frozen_dev = read(ROOT / "calibration_v2/protocol_dev.json")
    dev.pop("run_id")
    frozen_dev.pop("run_id")
    compare(dev, frozen_dev, "P7 development")
    out = tmp / "calibration"
    run(sys.executable, str(ROOT / "calibration_v2/run_calibration.py"), "--output-dir", str(out),
        "--run-id", "phase3-regression")
    matrix = read(out / "separability.json")
    frozen_matrix = read(ROOT / "calibration_v2/separability.json")
    matrix.pop("run_id")
    frozen_matrix.pop("run_id")
    compare(matrix, frozen_matrix, "six diagnostic axes")
    for name in ("B1", "B3", "B4"):
        sample, frozen = (read(folder / name / "metrics.json") for folder in (out, ROOT / "calibration_v2"))
        sample.pop("run_id")
        frozen.pop("run_id")
        compare(sample, frozen, f"D1–D6 {name}")
    diagnostics = {
        "P7_blind_controls": blind,
        "P7_development_seeds": sorted(map(int, dev["seeds"])),
        "D1_to_D6_regimes": {k: v["regimes"] for k, v in matrix["profiles"].items()},
        "dual_channel_refits": ["B1", "B3", "B4"],
        "phase_one_profiles_reused": ["B2", "B5"],
        "pairwise_separation_counts": {k: v["count"] for k, v in matrix["pairs"].items()},
    }
    for part, name in (("P8", "stuttering_and_order"), ("P9", "factorized_readout")):
        folder = ROOT / "interface" / name
        symbolic = json.loads(run(sys.executable, str(folder / "symbolic_check.py")))
        # Use the simulation function, since its CLI publishes results in the Phase II tree.
        source = "import json,sys,toy_sim; print(json.dumps([toy_sim.run(s) for s in json.loads(sys.argv[1])]))"
        fresh = json.loads(run(sys.executable, "-c", source, json.dumps(seeds), cwd=folder))
        compare(fresh, read(folder / "metrics.json")["per_seed"], part)
        diagnostics[part] = {"symbolic": symbolic, "replayed_seeds": [r["seed"] for r in fresh]}
    return diagnostics


def score_archive(cfg, pinned):
    archived = read(ROOT / "equations/mismatch_metrics.json")
    file = ROOT / "equations" / archived["forecast_archive"]
    check(evidence_digest(file) == archived["archive_sha256"], "P16 archive digest mismatch")
    check(archived["run_id"] == pinned["tasks"]["P16"]["run_id"], "wrong formal P16 run")
    validate_results(archived, file)
    science = pinned["scientific_results"]
    pooled = {}
    for payload in archived["challenges"]["seeds"].values():
        by_world = {name: payload[name]["decisions"] for name in payload["acceptance"]}
        for name, counts in acceptance_by_world(by_world, cfg["acceptance"]).items():
            row = pooled.setdefault(name, {"accepted_worlds": 0, "tested_worlds": 0})
            row["accepted_worlds"] += counts["successes"]
            row["tested_worlds"] += counts["worlds"]
    compare(pooled, science["registered_interventions"], "P16 acceptance")
    compare(archived["matrix"]["nrmse_matrix"], science["blind_matrix"], "P16 published matrix")
    with ZipFile(file) as packed:
        members = len(packed.namelist())
    return {
        "run_id": archived["run_id"], "archive_sha256": archived["archive_sha256"],
        "archive_members": members, "archive_bytes": file.stat().st_size,
        "seeds": cfg["seeds"], "test_worlds_per_seed": cfg["splits"]["test"],
        "bootstrap_replicates": cfg["statistics"]["bootstrap_replicates"],
        "pooled_nrmse": archived["matrix"]["nrmse_matrix"],
        "matrix_verdicts": {b: r["decision"]["verdict"] for b, r in archived["matrix"]["rows"].items()},
        "registered_interventions": pooled,
        "wrong_schedule_adjusted_gap_by_seed": {
            seed: data["wrong_controls"]["wrong_schedule"]["adjusted_gap"]
            for seed, data in archived["challenges"]["seeds"].items()
        },
        "shells": archived["shells"]["shells"],
        "shells_rescored": sum(len(group["shells"]) for seed in archived["shells"]["seeds"].values()
                               for group in seed.values()),
        "scope": "Scores, per-world losses, paired intervals, categorical certificates and shell baselines rescored from the sealed archive.",
    }


def regression():
    if not __debug__:
        raise RuntimeError("Phase II controls require Python assertions")
    limits = read(HERE / "protocol.json")["regression"]
    commit = limits["phase2_commit"]
    source_revision(commit)
    pinned = read(ROOT / "acceptance_v2.json")
    cfg = protocol()
    check(limits["phase2_protocol_lf_sha256"] == pinned["protocol_hash"], "protocol pin mismatch")
    p16 = score_archive(cfg, pinned)
    with TemporaryDirectory(prefix="resymbol-phase3-regression-") as folder:
        diagnostics = diagnostic_regression(Path(folder), cfg["seeds"])
    source_revision(commit)
    return {"phase2_revision": commit, "phase2_protocol_sha256_lf": pinned["protocol_hash"],
            "P16": p16, "rerun": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="publish a fresh Phase III regression receipt")
    args = parser.parse_args()
    result = regression()
    if args.record:
        RECEIPT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        compare(result, read(RECEIPT), "phase III regression receipt")
    print(f"Verified P16 archive and {result['P16']['shells_rescored']} seed/task/shell cells, P7, D1–D6, P8 and P9.")
