"""Check the Phase I experiment code, gate thresholds and published matrix against Git."""

from pathlib import Path
import subprocess


REPOSITORY = Path(__file__).resolve().parents[2]
BASELINE = "0b57d1bd5e5d03ca122a4591852bf88a8637c2de"


def verify_frozen_baseline():
    # Derive the file set from the accepted revision so new Phase II scripts
    # are allowed, while removal or renaming of a Phase I gate is detected.
    original = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASELINE, "--", "proof/core", "proof/branches"],
        cwd=REPOSITORY, encoding="utf-8",
    ).splitlines()
    scripts = [path for path in original if path.endswith(".py")]
    if not scripts:
        raise RuntimeError("Frozen Phase I Python scripts missing from baseline")
    tracked = [*scripts, "proof/predictions_matrix.md"]
    diff = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", BASELINE, "--", *tracked],
        cwd=REPOSITORY, encoding="utf-8",
    ).splitlines()
    if diff:
        raise RuntimeError("Phase I baseline differs:\n" + "\n".join(diff))
    print(f"Phase I snapshot {BASELINE}: {len(scripts)} scripts and predictions matrix match")


if __name__ == "__main__":
    verify_frozen_baseline()
