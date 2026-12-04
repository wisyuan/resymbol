"""Rebuild phase-II evidence against the preregistered blind protocol."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from verify_gate import ALLOWED, CORE, ROOT, check, local_path, reachable, scan
from verify_gate import self_test as proof_scanner_self_test


FROZEN_PROTOCOL = "ab1f006b2e354eceb52d727836a05594d628c47ceb03c64ff90681210c9b73b3"
REQUIRED_V2 = {
    "P7": ("Branches.B1ContinuousFlow", ["b1_fixed_dim_capacity_obstruction"]),
    "P8": ("Interface.StutteringAndOrder", ["stuttering_semiconj_compose", "order_mismatch_pseudo_b5",
                                            "commuting_adjacent_events"]),
    "P9": ("Interface.FactorizedReadout", ["factorized_product_semiconj", "unfactored_aliasing_obstruction",
                                           "factorial_2x2_recovery"]),
    "P10": ("Branches.B5CausalPruning", ["causal_cone_intersection_exact", "early_cutoff_exactness",
                                        "selector_net_speedup_iff"]),
    "P11": ("Equations.B1Generator", ["b1_gauge_conjugacy_invariance", "b1_euler_discretization_bound",
                                      "b1_fixed_horizon_euler_bound"]),
    "P12": ("Equations.B2OperatorField", ["b2_galerkin_projection_exact",
                                          "b2_gram_spectrum_gauge_invariant", "b2_dynamic_truncation_bound"]),
    "P13": ("Equations.B3AttractorRewrite", ["b3_potential_well_contraction", "b3_minimal_write_set_identifiable",
                                             "b3_semantic_reads_suffice", "b3_sample_witness_lower_bounds"]),
    "P14": ("Equations.B4HybridAutomaton", ["b4_hybrid_trajectory_unique", "b4_guard_threshold_identifiable",
                                           "b4_guard_example", "b4_no_slope_bound_counterexample"]),
    "P15": ("Equations.B5MoriZwanzig", ["b5_discrete_mori_zwanzig_identity",
                                        "b5_finite_rank_markov_embedding", "b5_augmented_residual_step",
                                        "b5_zero_kernel_hidden_split"]),
}
FOLDERS = {
    "P8": "interface/stuttering_and_order", "P9": "interface/factorized_readout",
    "P10": "branches/B5_non_markov_history/causal_pruning", "P11": "equations/B1_generator",
    "P12": "equations/B2_operator_field", "P13": "equations/B3_attractor_rewrite",
    "P14": "equations/B4_hybrid_automaton", "P15": "equations/B5_mori_zwanzig",
}
RECEIPTS = ROOT / ".lake" / "phase2"


def read_json(path):
    def invalid(token):
        raise ValueError(f"{path}: nonfinite JSON {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def protocol():
    path = CORE / "blind_protocol.json"
    digest = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
    check(digest == FROZEN_PROTOCOL, "blind protocol differs from frozen design")
    return read_json(path)


def run(argv, record, *, stdin=None, timeout=None):
    start = time.monotonic()
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="",
               RESYMBOL_RUN_ID=record["run_id"])
    if record.get("task") == "self-test":
        env["RESYMBOL_PROTOCOL_DEV_OUTPUT"] = str(RECEIPTS / "protocol_dev_selftest.json")
    print(">", " ".join(map(str, argv)), flush=True)
    p = subprocess.run(argv, cwd=ROOT, env=env, input=stdin, capture_output=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    print(p.stdout, end="", flush=True)
    print(p.stderr, end="", file=sys.stderr)
    record["commands"].append({"argv": [str(a) for a in argv], "exit": p.returncode,
                               "seconds": round(time.monotonic() - start, 3)})
    p.check_returncode()
    return p.stdout


def check_proofs(task, record, *, build=True):
    module, required = REQUIRED_V2[task]
    name = "ReSymbol." + module
    check(name in reachable(), f"{name} absent from root imports")
    source = scan(local_path(name))
    printed = re.findall(r"^\s*#print\s+axioms\s+([\w.]+)\s*$", source, re.M)
    local = set(re.findall(r"\b(?:theorem|lemma)\s+([\w']+)", source))
    full = {n.rsplit(".", 1)[-1]: n for n in printed}
    check(set(required) <= local & full.keys(), f"{task}: missing declaration or #print {set(required) - (local & full.keys())}")
    if build:
        run(["lake", "build", name], record)
        run(["lake", "build"], record)
    commands = "import ReSymbol\n" + "".join(f"#check {full[n]}\n#print axioms {full[n]}\n" for n in required)
    if task == "P7":
        commands += ("example {N d : ℕ} (h : d < N) : "
                     "¬ ∃ E : (Fin N → ℝ) →ₗ[ℝ] (Fin d → ℝ), Function.Injective E := "
                     + full[required[0]] + " h\n")
    out = run(["lake", "env", "lean", "--stdin"], record, stdin=commands)
    statements = read_json(CORE/"theorem_statements_v2.json")
    for n in required:
        typ = re.search(rf"^{re.escape(full[n])}(?=[.{{ (:\n])[\s\S]*?(?=\n'{re.escape(full[n])}' )",out,re.M)
        check(typ and " ".join(typ[0].split()) == statements.get(full[n]),
              f"compiled proposition changed: {full[n]}")
        matches = re.search(rf"'{re.escape(full[n])}' (?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])", out)
        check(matches, f"missing independent audit: {full[n]}")
        axioms = {a.strip() for a in (matches[1] or "").split(",") if a.strip()}
        check(axioms <= ALLOWED, f"unapproved axioms: {axioms - ALLOWED}")
        record["axioms"][full[n]] = sorted(axioms)


def fresh_metrics(path, run_id, before=None):
    check(path.is_file(), f"missing {path}")
    check(before is None or path.stat().st_mtime_ns != before, f"stale {path}")
    data = read_json(path)
    check(data.get("run_id") == run_id, f"wrong run in {path}")
    check(data.get("protocol_hash") == FROZEN_PROTOCOL, f"wrong protocol in {path}")
    check(data.get("schema_version") == protocol()["schema_version"], f"incorrect schema version in {path}")
    return data


def evidence_digest(path):
    payload = path.read_bytes()
    if path.suffix in {".py", ".md", ".lean", ".json"}:
        payload = payload.replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


def source_evidence(task):
    paths = {CORE / "blind_protocol.json"}
    if task in REQUIRED_V2:
        paths.add(local_path("ReSymbol." + REQUIRED_V2[task][0]))
    if task == "P7":
        paths.update((CORE / name) for name in (
            "inverse_id_schema.py", "blind_evaluator.py", "blind_worker.py", "blind_selftest.py",
            "protocol_fixtures.py", "benchmark_views.py", "blind_example.json", "blind_acceptance.py",
            "interface_diagnostics.py"))
        paths.update((ROOT / "calibration_v2").rglob("*.py"))
    if task in FOLDERS:
        paths.update((ROOT / FOLDERS[task]).glob("*.py"))
    if task == "P16":
        paths.update(p for name in ("verify_equation_mismatch.py","blind_matrix.py","blind_challenges.py",
                                    "blind_shells.py","verify_blind_archive.py","parameter_bounds.py")
                     if (p := CORE/name).is_file())
    return paths


def require_receipt(task):
    path = RECEIPTS / f"{task}.json"
    check(path.is_file(), f"run --task {task} first")
    previous = read_json(path)
    check(previous["complete"] and previous["protocol_hash"] == FROZEN_PROTOCOL and previous.get("digests"),
          f"{task} has no completed receipt for the frozen protocol")
    for name, digest in previous["digests"].items():
        check(evidence_digest(ROOT / name) == digest, f"{task} evidence changed: {name}")


def self_test(record):
    protocol()
    proof_scanner_self_test()
    from blind_acceptance import score_verdict
    constant_unknown = {"verdict": "inconclusive", "compatible": ["B1", "B5"]}
    check(not score_verdict("parity", constant_unknown) and not score_verdict("twins", constant_unknown),
          "blind acceptance allowed a universal abstainer")
    from inverse_id_schema import public_view
    from interface_diagnostics import (detect_transition_boundaries, eval_factor_separation,
                                       eval_pseudo_b5_check, score_boundaries, validate_interface_metrics)
    import numpy as np
    example = read_json(CORE / "blind_example.json")
    training = public_view(example["train"], training=True)
    request = public_view(example["request"], training=False)
    effects = {int(u): float(y - x) for u, x, y in zip(
        training["ops"].ravel(), training["obs"].ravel(), training["targets"].ravel(), strict=True)}
    prefix = request["obs"].shape[1]
    prediction = request["obs"][0, -1, 0] + np.cumsum(
        [effects[int(u)] for u in request["ops"][0, prefix:, 0]])
    check(np.array_equal(prediction, np.asarray(example["expected_prediction"]).ravel()), "wire example misaligned")
    events = detect_transition_boundaries([0, 1, 1, 1, 2, 2])
    check(events["boundaries"] == [1, 4], "prefix event detector mismatch")
    check(detect_transition_boundaries([0, 1, 1, 9])["boundaries"][:1] == [1], "future changed past event")
    events["boundary_score"] = score_boundaries(events["boundaries"], [1, 4], tolerance=0)
    check(events["boundary_score"]["matched"] == 2 and score_boundaries([1, 2], [2], 1)["matched"] == 1,
          "one-to-one event matching failed")
    events.update(eval_pseudo_b5_check([.01, .02, .08, .32], [0, 0, 0, 0]))
    check(events["is_pseudo_b5"] and validate_interface_metrics(events), "known stuttering control failed")
    residual = eval_pseudo_b5_check([.1, .3, 1.2, 4.8], [.4, .4, .4, .4])
    check(not residual["is_pseudo_b5"], "persistent history error mislabeled as resolved")
    factor = eval_factor_separation([1], [.01], [1], four_cells=[0, 0, 0, 1], interaction_tolerance=.01)
    check(validate_interface_metrics(factor) and factor["detectable_interaction"], "missed product interaction")
    run([sys.executable, CORE / "blind_selftest.py"], record, timeout=180)
    run([sys.executable, CORE / "protocol_fixtures.py"], record, timeout=60)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        sample = Path(folder) / "metrics.json"
        sample.write_text(json.dumps({"run_id": "old", "protocol_hash": FROZEN_PROTOCOL}))
        try:
            fresh_metrics(sample, "new")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted metrics from another run")


def p7(record):
    self_test(record)
    run([sys.executable, CORE / "verify_frozen_baseline.py"], record)
    run([sys.executable, CORE / "verify_gate.py", "--all"], record)
    folder = ROOT / "calibration_v2"
    run([sys.executable, folder / "run_calibration.py", "--output-dir", folder,
         "--run-id", record["run_id"]], record)
    for key in ("B1", "B3", "B4"):
        metrics = fresh_metrics(folder / key / "metrics.json", record["run_id"])
        check(all(f"d{i}" in metrics for i in range(1, 7)), f"incomplete calibration {key}")
        check((folder / key / "summary.md").read_text(encoding="utf-8").strip(), f"missing {key} summary")
    matrix = fresh_metrics(folder / "separability.json", record["run_id"])
    from itertools import combinations
    pairs = {"/".join(p) for p in combinations(("B1", "B2", "B3", "B4", "B5"), 2)}
    check(set(matrix["pairs"]) == pairs and matrix["pairs_tested"] == len(pairs), "missing calibration pair")
    counts = [len(m["axes"]) for m in matrix["pairs"].values()]
    check(all(m["count"] == len(m["axes"]) for m in matrix["pairs"].values()) and
          sum(n >= 2 for n in counts) == matrix["pairs_at_least_two"], "calibration count mismatch")
    record["evidence"] = ["calibration_v2/separability.json", "calibration_v2/protocol_dev.json",
                          *[f"calibration_v2/{b}/metrics.json" for b in ("B1", "B3", "B4")]]


def branch(task, record):
    folder = ROOT / FOLDERS[task]
    run([sys.executable, folder / "symbolic_check.py"], record, timeout=60)
    script = {"P8":"toy_sim.py", "P9":"toy_sim.py", "P10":"pruning_sim.py"}.get(task, "inverse_id.py")
    metrics_path = folder / ("id_metrics.json" if script == "inverse_id.py" else "metrics.json")
    before = metrics_path.stat().st_mtime_ns if metrics_path.exists() else None
    run([sys.executable, folder / script], record, timeout=60)
    metrics = fresh_metrics(metrics_path, record["run_id"], before)
    if task in {"P8", "P9"}:
        from interface_diagnostics import validate_interface_metrics
        check([r["seed"] for r in metrics["per_seed"]] == protocol()["seeds"], "missing frontend seed")
        for row in metrics["per_seed"]:
            validate_interface_metrics(row)
            if task == "P8":
                match, positive = row["boundary_score"], row["history_positive"]
                check(min(match["precision"], match["recall"]) >= .9 and row["stuttering_ratio"] >= .5
                      and row["is_pseudo_b5"] and row["raw_mean_error"] >= 5*row["aligned_mean_error"]
                      and row["prefix_suffix_stability"] and not positive["is_pseudo_b5"]
                      and positive["common_worst_absolute_error"] >= 1, "P8 closure or history control")
            else:
                check(row["factored_spillover"] < .25*row["raw_mixed_spillover"]
                      and row["cross_pos_intervention_acc"] >= .95 and row["online_prefix_stable"]
                      and row["product_control"]["decision"] == "interaction"
                      and row["masked_interaction"]["decision"] == "unknown", "P9 interaction or spillover")
    elif task == "P10":
        check(metrics["exact_match_rate"] == 1 and metrics["controls"]["stale_versions_rejected"] == 2,
              "P10 stale or incorrect cache")
        for seed in protocol()["seeds"]:
            measured = metrics["seed_results"][str(seed)]
            check(set(measured["sparse"]) == {"32","128","512"} and measured["sparse"]["512"]["net_vs_full"] >= .7
                  and measured["full_dependency_chain"]["net_vs_full"] <= 0
                  and measured["expensive_selector"]["net_vs_full"] <= 0, "P10 cost controls")
    elif script == "inverse_id.py":
        from inverse_id_schema import validate_id_metrics
        import numpy as np
        validate_id_metrics(metrics)
        check([r["seed"] for r in metrics["seed_results"]] == protocol()["seeds"], "missing identification seed")
        with np.load(folder / metrics["prediction_ref"], allow_pickle=False) as archive:
            for row in metrics["seed_results"]:
                validate_id_metrics(row)
                seed = row["seed"]
                pred, true = archive[f"seed_{seed}"], archive[f"targets_{seed}"]
                mask = np.broadcast_to(archive[f"mask_{seed}"], pred.shape)
                squared = np.where(mask, ((pred-true)/archive[f"scale_{seed}"])**2, 0.)
                loss = np.sqrt(np.mean(squared.sum(axis=(1,2))/mask.sum(axis=(1,2))))
                check(abs(loss-row["in_family_rollout_nrmse"]) < 1e-10 and loss < .05,
                      f"{task} reconstruction from sealed arrays failed")
                check(row["parameter_recovery_err"] < .05, f"{task} in-family parameter error too high")
                if task == "P12":
                    check(all(r["sample_operator_rank"] == r["dimension"] and
                              r["labelled_gram_relative_frobenius"] < .05 for r in row["dimension_results"]),
                          "P12 label-sensitive Gram matrix")
                elif task == "P13":
                    check(row["semantic_read_f1"] == row["write_f1"] == 1 and
                          min(row["input_coverage"].values()) == 1 and
                          np.all(archive[f"scale_{seed}"] == protocol()["normalization"]["constant_or_categorical_range"]),
                          "P13 category normalization or read/write witnesses")
                elif task == "P14":
                    lo, hi = row["certified_calibration_bracket"]
                    check(lo <= row["threshold_truth"] <= hi and row["measured_jump"] > row["within_side_bound"],
                          "P14 guard bracket")
    check((folder / "summary.md").read_text(encoding="utf-8").strip(), f"{task} empty summary")
    record["evidence"] = [metrics_path.relative_to(ROOT).as_posix()]
    if script == "inverse_id.py":
        record["evidence"].append((folder / metrics["prediction_ref"]).relative_to(ROOT).as_posix())


def integration(record):
    for task in FOLDERS:
        require_receipt(task)
    target = ROOT / "equations" / "mismatch_metrics.json"
    before = target.stat().st_mtime_ns if target.exists() else None
    run([sys.executable, CORE / "verify_equation_mismatch.py"], record)
    result = fresh_metrics(target, record["run_id"], before)
    from verify_equation_mismatch import validate_results
    package = target.parent/result["forecast_archive"]
    check(result["archive_sha256"] == evidence_digest(package), "mismatch forecast bundle changed")
    validate_results(result,package)
    check((ROOT / "equations_and_interface_guide.md").is_file(), "missing engineering guide")
    record["evidence"] = ["equations/mismatch_metrics.json", "equations_and_interface_guide.md",
                          package.relative_to(ROOT).as_posix()]


def export_acceptance():
    tasks = {}
    for task in (*REQUIRED_V2,"P16"):
        require_receipt(task)
        record = read_json(RECEIPTS/f"{task}.json")
        for cmd in record["commands"]:
            cmd["argv"] = [("python" if arg == sys.executable else
                            arg.removeprefix(str(ROOT)+os.sep).replace("\\","/")) for arg in cmd["argv"]]
        tasks[task] = record
    tooling = [CORE/"verify_gate_v2.py", CORE/"theorem_statements_v2.json",ROOT/"ReSymbol.lean",
               ROOT/"ReSymbol"/"PhaseTwoExamples.lean"]
    blind = read_json(ROOT/"equations"/"mismatch_metrics.json")
    interventions = [s["acceptance"] for s in blind["challenges"]["seeds"].values()]
    rates = {name:{"accepted_worlds":sum(r[name]["successes"] for r in interventions),
                   "tested_worlds":sum(r[name]["worlds"] for r in interventions)}
             for name in interventions[0]}
    report = {"protocol_hash":FROZEN_PROTOCOL, "schema_version":protocol()["schema_version"],
              "audit_sources":{p.relative_to(ROOT).as_posix():evidence_digest(p) for p in tooling},
              "scientific_results":{"blind_matrix":blind["matrix"]["nrmse_matrix"],
                                    "registered_interventions":rates,
                                    "verdicts_and_assumptions":"equations_and_interface_guide.md"},
              "commands_succeeded":all(c["exit"] == 0 for t in tasks.values() for c in t["commands"]),
              "tasks":tasks}
    out = ROOT/"acceptance_v2.json"
    pending = out.with_suffix(".json.new")
    pending.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    pending.replace(out)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--task", choices=[*REQUIRED_V2, "P16"])
    options = args.parse_args()
    protocol()
    tasks = [*REQUIRED_V2, "P16"] if options.all else ["self-test" if options.self_test else options.task]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    build_record = None
    if options.all:
        build_record = {"run_id":uuid.uuid4().hex,"task":"rebuild","commands":[]}
        run(["lake","build", *["ReSymbol."+mod for mod,_ in REQUIRED_V2.values()]],build_record)
        run(["lake","build"],build_record)
    for task in tasks:
        record = {"task": task, "run_id": uuid.uuid4().hex, "commands": [], "axioms": {},
                  "protocol_hash": FROZEN_PROTOCOL, "complete": False}
        try:
            if task in FOLDERS or task == "P16":
                require_receipt("P7")
            if task in REQUIRED_V2:
                if build_record is not None:
                    record["shared_build_id"] = build_record["run_id"]
                    record["commands"].extend(build_record["commands"])
                check_proofs(task, record, build=build_record is None)
            if task == "P7":
                p7(record)
            elif task == "P16":
                integration(record)
            elif task == "self-test":
                self_test(record)
            else:
                branch(task, record)
            evidence = source_evidence(task) | {ROOT / p for p in record.get("evidence", ())}
            record["digests"] = {p.relative_to(ROOT).as_posix(): evidence_digest(p) for p in sorted(evidence)}
            record["complete"] = True
        finally:
            (RECEIPTS / f"{task}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"{task} passed ({record['run_id']})", flush=True)
    if options.all:
        export_acceptance()


if __name__ == "__main__":
    main()
