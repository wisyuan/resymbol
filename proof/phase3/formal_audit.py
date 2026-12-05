"""Rebuild the phase III proofs and independently query the Lean kernel."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
from verify_gate import ALLOWED, check, reachable, scan


MODULE = "ReSymbol.Phase3"
SOURCE = ROOT / "ReSymbol" / "Phase3.lean"
RECEIPT = Path(__file__).with_name("formal_results.json")
REQUIRED = {
    "necessity": [
        "collision_error", "proper_subview_no_decoder", "equal_prior_optimal_error",
        "xor_erased_transcript_counts", "xor_full_recovers", "xor_all_words_realizable",
        "xor_proper_view_fails",
    ],
    "B1": ["affine_word_response"],
    "B2": ["field_rank_obstruction", "response_rank_with_noise", "robust_field_bottleneck"],
    "B3": ["noisy_four_corner", "parity_excludes_affine"],
    "B4": ["noisy_guard_margin", "noisy_kink_margin"],
    "B5": ["matched_history_response", "conjugate_queries", "companion_intervention_equivalence"],
}


def lake(*arguments, stdin=None):
    result = subprocess.run(
        ["lake", *arguments], cwd=ROOT, input=stdin, capture_output=True,
        encoding="utf-8", errors="strict",
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def audit():
    names = [name for group in REQUIRED.values() for name in group]
    source = scan(SOURCE)
    declared = set(re.findall(r"^theorem (\w+)", source, flags=re.MULTILINE))
    check(set(names) == declared, "audit list differs from public theorems")
    check(MODULE in reachable(), "phase III proofs not imported by ReSymbol")
    lake("build", MODULE)
    lake("build", "ReSymbol")
    full = [f"{MODULE}.{name}" for name in names]
    queries = "import ReSymbol\n" + "".join(
        f"#check {name}\n#print axioms {name}\n" for name in full
    )
    output = lake("env", "lean", "--stdin", stdin=queries)
    declarations = {}
    for name in full:
        pattern = (
            rf"^{re.escape(name)}(?=[.{{ (:\n])([\s\S]*?)^'{re.escape(name)}' "
            rf"(?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])"
        )
        match = re.search(pattern, output, flags=re.MULTILINE)
        check(match is not None, f"declaration or kernel audit missing for {name}")
        axioms = sorted(a.strip() for a in (match[2] or "").split(",") if a.strip())
        check(set(axioms) <= ALLOWED, f"unapproved axioms for {name}: {axioms}")
        declarations[name] = {"statement": " ".join((name + match[1]).split()), "axioms": axioms}
    source_hash = hashlib.sha256(SOURCE.read_text(encoding="utf-8").encode()).hexdigest()
    return {
        "module": MODULE, "source_sha256_lf": source_hash,
        "toolchain": (ROOT / "lean-toolchain").read_text().strip(),
        "commands": ["lake build ReSymbol.Phase3", "lake build ReSymbol", "lake env lean --stdin"],
        "kernel": lake("env", "lean", "--version").strip(),
        "groups": REQUIRED, "declarations": declarations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the freshly verified receipt")
    args = parser.parse_args()
    result = audit()
    if args.record:
        RECEIPT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        check(result == json.loads(RECEIPT.read_text(encoding="utf-8")), "receipt differs from kernel output")
    print(f"Verified {len(result['declarations'])} declarations in {MODULE}")
