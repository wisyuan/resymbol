#!/usr/bin/env python3
"""Build all model modules and audit every project theorem's axiom dependencies."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ENV = os.environ.copy()
preferred = ENV.get("RESYMBOL_LEAN_BIN", "/workspace/.tools/lean-4.36.0-linux/bin")
if Path(preferred, "lake").is_file():
    ENV["PATH"] = preferred + os.pathsep + ENV.get("PATH", "")
if not shutil.which("lake", path=ENV.get("PATH")):
    raise SystemExit("Install the toolchain pinned in lean-toolchain, or set RESYMBOL_LEAN_BIN.")


def run(args, log=None):
    result = subprocess.run(args, cwd=ROOT, env=ENV, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log:
        (ROOT / "research" / log).write_text(result.stdout)
    if result.returncode:
        print(result.stdout)
        raise SystemExit(result.returncode)
    return result.stdout


files = sorted((ROOT / "Reasoning").glob("*.lean"))
theorems = []
source_hashes = {}


def without_comments(code):
    """Strip Lean line comments and nested block comments, preserving newlines."""
    output, i, depth = [], 0, 0
    while i < len(code):
        if code.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and code.startswith("-/", i):
            depth -= 1
            i += 2
        elif not depth and code.startswith("--", i):
            i = code.find("\n", i)
            if i < 0:
                break
        else:
            output.append(code[i] if not depth or code[i] == "\n" else " ")
            i += 1
    return "".join(output)


for path in files:
    code = without_comments(path.read_text())
    if re.search(r"\b(sorry|admit|native_decide|unsafe)\b|^\s*(axiom|constant)\s", code, re.M):
        raise SystemExit(f"Untrusted placeholder or declaration in {path.name}")
    source_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    namespaces = []
    for line in code.splitlines():
        ns = re.match(r"^namespace\s+([\w.]+)\s*$", line)
        end = re.match(r"^end\s+([\w.]+)\s*$", line)
        theorem = re.match(r"^(?:@\[[^\]]+\]\s+)?theorem\s+([\w.]+)", line)
        if ns:
            namespaces.append(ns.group(1))
        elif end:
            if not namespaces or namespaces[-1] != end.group(1):
                raise SystemExit(f"Unrecognized namespace ending: {line}")
            namespaces.pop()
        elif theorem and not line.lstrip().startswith(("--", "/", "*")):
            theorems.append(".".join(namespaces + [theorem.group(1)]))

build = run(["lake", "build"], "build.log")
audit = "import Reasoning\n\n" + "\n".join("#print axioms " + x for x in theorems) + "\n"
with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", delete=False) as handle:
    handle.write(audit)
    audit_path = Path(handle.name)
try:
    axiom_output = run(["lake", "env", "lean", str(audit_path)], "axioms.log")
finally:
    audit_path.unlink(missing_ok=True)

audited = re.findall(r"^'([^']+)' (?:depends on axioms|does not depend on any axioms)",
                     axiom_output, re.M)
if set(audited) != set(theorems):
    raise SystemExit("Axiom output did not cover the exact theorem set.")
axioms = set()
for group in re.findall(r"depends on axioms:\s*\[([^\]]*)\]", axiom_output):
    axioms.update(x.strip() for x in group.split(",") if x.strip())
allowed = {"propext", "Classical.choice", "Quot.sound"}
if axioms - allowed:
    raise SystemExit(f"Unexpected axiom dependencies: {axioms - allowed}")

source_hashes.update({name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                     for name in ["Reasoning.lean", "Proof.lean", "lean-toolchain",
                                  "lakefile.toml", "lake-manifest.json"]})
manifest = json.loads((ROOT / "lake-manifest.json").read_text())
result = {
    "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    "status": "passed",
    "lean": run(["lake", "env", "lean", "--version"]).strip(),
    "toolchain": (ROOT / "lean-toolchain").read_text().strip(),
    "mathlib_revision": next(p["rev"] for p in manifest["packages"] if p["name"] == "mathlib"),
    "commands": ["lake build", "lake env lean <generated #print axioms file>"],
    "theorem_count": len(theorems),
    "theorems": theorems,
    "axioms_used": sorted(axioms),
    "placeholder_scan": "passed; no sorry, admit, native_decide, unsafe, axiom or constant declarations",
    "source_sha256": source_hashes,
    "logs": ["build.log", "axioms.log"],
    "scope": "All theorem declarations in Reasoning/*.lean; empirical validity and unformalized proposals excluded."
}
(ROOT / "research" / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(f"PASS: {len(theorems)} project theorems built and audited.")
print("Axioms: " + ", ".join(sorted(axioms)))
print("Details: research/verification.json")
