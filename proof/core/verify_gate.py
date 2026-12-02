"""Run the locked project's proof, axiom and numerical acceptance checks."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from diagnostics import validate_metrics_schema


ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "core"
BRANCHES = {
    "P1": ("B1ContinuousFlow", "B1_continuous_flow"),
    "P2": ("B2VariableDimFunc", "B2_variable_dim_func"),
    "P3": ("B3SparseRewrite", "B3_sparse_rewrite"),
    "P4": ("B4HybridSwitched", "B4_hybrid_switched"),
    "P5": ("B5NonMarkovHistory", "B5_non_markov_history"),
}
REQUIRED = {
    "Core.Decoupling": ("approx_decoupling_rollout_bound", "approx_decoupling_linear_bound",
                        "approx_decoupling_contractive_bound", "probe_illusion_counterexample"),
    "Core.Redundancy": ("decoupled_strictly_cheaper_threshold", "context_savings_tendsto_one"),
    "Branches.B1ContinuousFlow": ("b1_perturbation_lipschitz", "b1_noncomm_witness",
                                  "b1_storage_fixed_dim"),
    "Branches.B2VariableDimFunc": ("b2_cross_embedding_invariance", "b2_effective_dim_scaling",
                                   "b2_support_growth_bound"),
    "Branches.B3SparseRewrite": ("b3_frame_zero_spillover", "b3_disjoint_ops_commute",
                                 "b3_overlapping_ops_noncomm", "b3_attractor_threshold_step"),
    "Branches.B4HybridSwitched": ("b4_continue_vs_restart_separation",
                                  "b4_piecewise_smooth_boundary_jump"),
    "Branches.B5NonMarkovHistory": ("b5_no_markov_closure", "b5_minimal_memory_restoration"),
}
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def lean_code(source):
    """Mask nested Lean comments and string literals, retaining line boundaries."""
    parts = []
    depth = i = 0
    while i < len(source):
        pair = source[i:i + 2]
        if pair == "/-":
            depth += 1
            parts.append(" ")
            i += 2
        elif depth and pair == "-/":
            depth -= 1
            i += 2
        elif depth:
            if source[i] == "\n":
                parts.append("\n")
            i += 1
        elif pair == "--":
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
        elif source[i] == '"':
            i += 1
            while i < len(source) and source[i] != '"':
                i += 2 if source[i] == "\\" else 1
            i += 1
            parts.append(" ")
        else:
            parts.append(source[i])
            i += 1
    check(depth == 0, "unterminated Lean comment")
    return "".join(parts)


def scan(path):
    code = lean_code(path.read_text(encoding="utf-8"))
    reject_placeholder(code, str(path))
    return code


def reject_placeholder(code, label):
    match = re.search(r"\b(sorry|admit|axiom|opaque)\b", code)
    check(not match, f"forbidden declaration or proof in {label}: {match and match.group()}")


def imports(code):
    result = set()
    for line in re.findall(r"^\s*(?:public\s+)?import\s+([^\n]+)", code, re.M):
        result.update(name for name in line.split() if name.startswith("ReSymbol."))
    return result


def local_path(module):
    return ROOT.joinpath(*module.split(".")).with_suffix(".lean")


def reachable():
    seen = set()
    pending = list(imports(scan(ROOT / "ReSymbol.lean")))
    while pending:
        module = pending.pop()
        if module not in seen:
            seen.add(module)
            pending.extend(imports(scan(local_path(module))) - seen)
    return seen


def run(argv, *, stdin=None, timeout=None):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="")
    print(">", " ".join(map(str, argv)), flush=True)
    proc = subprocess.run(argv, cwd=ROOT, input=stdin, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, timeout=timeout)
    print(proc.stdout, end="")
    print(proc.stderr, end="", file=sys.stderr)
    proc.check_returncode()
    return proc.stdout


def audit(names):
    commands = "import ReSymbol\n" + "".join(f"#print axioms {name}\n" for name in names)
    output = run(["lake", "env", "lean", "--stdin"], stdin=commands)
    for name in names:
        record = re.search(rf"'{re.escape(name)}' (?:does not depend on any axioms|"
                           r"depends on axioms:\s*\[([^\]]*)\])", output)
        check(record, f"missing independent axiom audit: {name}")
        deps = {s.strip() for s in (record.group(1) or "").split(",") if s.strip()}
        check(deps <= ALLOWED, f"{name}: disallowed axioms {deps - ALLOWED}")


def verify_lean(modules, full):
    accessible = reachable()
    names = []
    if full:
        for path in (ROOT / "ReSymbol").rglob("*.lean"):
            scan(path)
    for module in modules:
        qualified = f"ReSymbol.{module}"
        check(qualified in accessible, f"{qualified} unreachable from root")
        code = scan(local_path(qualified))
        printed = re.findall(r"^\s*#print\s+axioms\s+([\w.]+)\s*$", code, re.M)
        missing = set(REQUIRED[module]) - {n.rsplit(".", 1)[-1] for n in printed}
        check(not missing, f"{module}: missing #print axioms for {missing}")
        declared = set(re.findall(r"\b(?:theorem|lemma)\s+([\w']+)", code))
        check(set(REQUIRED[module]) <= declared, f"{module}: missing local theorem declaration")
        names.extend(printed)
    run(["lake", "build"])
    audit(names)


def branch_thresholds(task, m):
    d1, d2, d3, d4, d5, d6 = (m[f"d{i}"] for i in range(1, 7))
    tests = {
        "P1": d2["regime"] == "smooth" and d2["smoothness_r2"] >= .85
              and d6["regime"] == "state_closed" and d6["state_dominance"] >= .8,
        "P2": d2["regime"] == "smooth" and d2["smoothness_r2"] >= .8 and d3["max_to_min_ratio"] >= 2
              and d3["regime"] == "scaling",
        "P3": d2["regime"] == "attractor_step" and d4["off_target_spillover"] <= .15
              and d4["regime"] == "sparse_local",
        "P4": min(d5["continue_acc"], d5["restart_acc"]) >= .9
              and d5["regime"] == "operator_switch" and d2["regime"] == "mode_switch",
        "P5": d1["regime"] == "divergent" and d6["truncation_drop"] >= .3
              and d6["regime"] == "history_dependent",
    }
    check(tests[task], f"{task} missed its preregistered thresholds: {m}")


def verify_python(task):
    if task == "P0":
        for script in ("decoupling_criterion.py", "remodeling_redundancy.py"):
            run([sys.executable, CORE / script])
        self_test()
        summary = CORE / "summary.md"
    elif task == "P6":
        run([sys.executable, CORE / "verify_separability.py"])
        matrix = (ROOT / "predictions_matrix.md").read_text(encoding="utf-8")
        check(all(f"B{i}" in matrix for i in range(1, 6)), "missing branch in matrix")
        return
    else:
        folder = ROOT / "branches" / BRANCHES[task][1]
        run([sys.executable, folder / "symbolic_check.py"])
        path = folder / "metrics.json"
        before = path.stat().st_mtime_ns if path.exists() else None
        run([sys.executable, folder / "toy_sim.py"], timeout=60)
        check(path.stat().st_mtime_ns != before, f"{task} did not produce fresh metrics")
        m = json.loads(path.read_text(encoding="utf-8"))
        validate_metrics_schema(m)
        check(m["branch_id"] == f"B{task[1:]}", f"metrics belong to {m['branch_id']}")
        branch_thresholds(task, m)
        summary = folder / "summary.md"
    check(summary.read_text(encoding="utf-8").strip(), f"empty {summary}")


def self_test():
    clean = '/- sorry /- axiom -/ -/\n-- admit\nexample : 1 = 1 := rfl'
    reject_placeholder(lean_code(clean), "valid proof")
    for test in ("theorem bad : False := by sorry", "axiom bad : False",
                 "theorem bad : False := by admit", "opaque bad : Bool := true"):
        try:
            reject_placeholder(lean_code(clean + "\n" + test), "negative control")
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid Lean source: {test}")
    try:
        validate_metrics_schema({"branch_id": "B1", "seed": 42})
    except ValueError:
        print("gate self-test passed (forbidden Lean tokens and incomplete JSON rejected)")
        return
    raise AssertionError("accepted incomplete metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--task", choices=["P0", *BRANCHES, "P6"])
    options.add_argument("--all", action="store_true")
    options.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    full = args.all or args.task == "P6"
    tasks = ["P0", *BRANCHES, "P6"] if full else [args.task]
    modules = [key for key in REQUIRED if key.startswith("Core.")] if "P0" in tasks else []
    modules += [f"Branches.{BRANCHES[t][0]}" for t in tasks if t in BRANCHES]
    verify_lean(modules, full)
    for task in tasks:
        verify_python(task)
        print(f"{task} passed", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
