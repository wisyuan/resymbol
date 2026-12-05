"""Replay the proof-track simulations, audit Lean, and verify the published P17–P24 ledger."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from audit_controls import audit as audit_controls
from branches_audit import audit as audit_branches
from ledger import build, collect_power
from phase3_io import HERE, ROOT, check_release, digest, read, write


CHECKS = [
    ("P17","release.py",[]),
    ("P18–P19","test_phase3.py",[]),
    ("P18 fault injection","fault_replay.py",[]),
    ("P19–P22","formal_audit.py",[]),
    ("P20–P22","branches_tests.py",[]),
    ("P23 toy tests","models/micro_tests.py",[]),
    ("P23 micro","models/micro.py",["--stage","rescore"]),
    ("P23 finite B3 compression","models/auxiliary_norm.py",[]),
    ("P23 transfer","transfer_audit.py",[]),
    ("P24 regression","regression_v2.py",[]),
]


def replay():
    evidence = []
    env = {**os.environ,"PYTHONUTF8":"1","PYTHONDONTWRITEBYTECODE":"1","OPENBLAS_NUM_THREADS":"1"}
    for task, file, args in CHECKS:
        cmd = [sys.executable,"-B",str(HERE/file),*args]
        result = subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,encoding="utf-8",errors="replace")
        if result.returncode:
            raise RuntimeError(f"{file} failed\n{result.stdout}\n{result.stderr}")
        evidence.append({"task":task,"command":" ".join(["python","-B","proof/phase3/"+file,*args]),"exit_code":0})
        print(f"passed {task}  {file}",flush=True)
    controls = audit_controls()
    branch = HERE/"branch_results/confirmation"
    if audit_branches(branch)!=read(branch/"decisions.json"):
        raise ValueError("independent branch evidence does not reproduce the sign-off")
    return evidence,controls


ARTIFACTS = {
    "P17":["phase3/protocol.json","phase3/release.json","phase3/registration/simulation_scope.json","phase3/power.json"],
    "P18":["phase3/controls/request_example.json","phase3/controls/test/manifest.json","phase3/controls/test/diagnostic_traces.npz","phase3/controls/fault_replay.json"],
    "P19":["ReSymbol/Phase3.lean","phase3/formal_results.json","phase3/controls/test/decision_lock.json","phase3/controls/negative_controls.json"],
    "P20":["phase3/branch_results/confirmation/results.json","phase3/branch_results/confirmation/forecast_lock.json","phase3/branch_results/confirmation/answer_lock.json"],
    "P21":["phase3/branch_results/confirmation/calibration.json","phase3/branch_results/confirmation/decisions.json"],
    "P22":["phase3/branch_results/summary.md","phase3/formal_notes.md"],
    "P23":["phase3/models/micro_release.json","phase3/models/micro_evidence/seals.json","phase3/models/micro_evidence/replay.json",
           "phase3/models/micro_evidence/results.json","phase3/models/micro_evidence/auxiliary_norm.json","phase3/transfer/pilot/release.json","phase3/transfer/confirmation/results.json"],
    "P24":["phase3/phase2_regression.json","phase3/decisions.json","phase3/figures/identification_evidence.png","phase3/RESEARCH_REPORT.md"],
}


def save_or_check(path, actual, record):
    if record:
        write(path,actual)
    elif read(path)!=actual:
        raise ValueError(f"replay does not reproduce {path.name}")


def main(record):
    evidence,controls = replay()
    save_or_check(HERE/"power.json",collect_power(),record)
    book = build()
    save_or_check(HERE/"decisions.json",book,record)
    names = list(read(HERE/"formal_results.json")["declarations"])
    if len(names)!=18:
        raise ValueError("incomplete kernel audit")
    receipts = {k:{name:digest(HERE.parent/name) for name in paths} for k,paths in ARTIFACTS.items()}
    accepted = {"scope":"simulation_only","protocol_sha256":check_release(),"checks":evidence,
                "formal_declarations":names,"acquisition":controls,"P17_to_P24":receipts,
                "branch_cases":len(book["branch_witnesses"]),"toy_confirmation_and_compression_cells":len(book["toy_view_experiments"]),
                "toy_transfer_checkpoints":len(book["toy_property_transfer"]["rows"])}
    save_or_check(HERE.parent/"acceptance_v3.json",accepted,record)
    print("Verified P17–P24, including simulation archives, frozen decisions and kernel statements.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all",action="store_true",required=True)
    parser.add_argument("--record",action="store_true",help="write the receipts of this verified replay")
    main(parser.parse_args().record)
