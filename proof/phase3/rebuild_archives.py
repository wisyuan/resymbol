"""Deterministically rebuild gitignored Phase III confirmation .npz archives and verify their SHA-256 seals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "models"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def needs_rebuild(directory, expected_hashes, force):
    if force:
        return True
    for name, expected in expected_hashes.items():
        target = directory / name
        if not target.exists() or sha256(target) != expected:
            return True
    return False


def install_verified(tmp_dir, target_dir, expected_hashes):
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in expected_hashes.items():
        src = tmp_dir / name
        actual = sha256(src)
        if actual != expected:
            raise ValueError(f"hash mismatch for {target_dir / name}: expected {expected}, got {actual}")
        shutil.copy2(src, target_dir / name)


def rebuild_branches(force):
    import branches_run as br
    import branches_worlds as worlds

    target = HERE / "branch_results" / "confirmation"
    f_lock = read(target / "forecast_lock.json")
    a_lock = read(target / "answer_lock.json")
    expected = {**f_lock["files"], **a_lock["files"]}
    if not needs_rebuild(target, expected, force):
        print("branches confirmation .npz already verified; skipping")
        return
    print("Rebuilding branch_results/confirmation/*.npz ...", flush=True)
    spec = read(HERE / "branches_spec.json")
    n = spec["split"]["confirm_worlds"]
    seed = spec["seeds"]["confirmation"]
    models, calibration = br.fitted_readers(spec)
    summary = br.phase2_summary()
    with TemporaryDirectory(prefix="resymbol-p3-branches-") as td:
        tmp = Path(td)
        for i, (family, size) in enumerate(br.CONFIRM_CASES):
            r = worlds.make_request(family, size, n, worlds.seeded(seed, i), calibration["B4"]["guard_bracket"])
            br.public_file(tmp, i, family, size, r, models[family], summary)
            key = f"{i}_{family}_{size}"
            with np.load(tmp / (key + "_forecast.npz"), allow_pickle=False) as f:
                req = {k: f[k] for k in ("x", "offsets", "ops", "pos", "dose", "boundary")}
            truth = worlds.execute(family, req, worlds.seeded(seed, i, 1))
            replay = worlds.execute(family, req, worlds.seeded(seed, i, 1), donor=True)
            extra = br.fixed_controls(family, size, req, worlds.seeded(seed, i, 2), n)
            np.savez_compressed(
                tmp / (key + "_answers.npz"),
                truth=truth.astype("f"),
                i2_replay_max_abs=np.max(abs(truth - replay)),
                **extra,
            )
        install_verified(tmp, target, expected)
    print(f"Verified {len(expected)} branch_results/confirmation/*.npz files")


def rebuild_transfer(force):
    import transfer_run as tr

    target = HERE / "transfer" / "confirmation"
    f_lock = read(target / "forecast_lock.json")
    a_lock = read(target / "answer_lock.json")
    expected = {
        "forecasts.npz": f_lock["files"]["forecasts.npz"],
        "responses.npz": a_lock["responses_sha256"],
    }
    if not needs_rebuild(target, expected, force):
        print("transfer confirmation .npz already verified; skipping")
        return
    print("Rebuilding transfer/confirmation/*.npz ...", flush=True)
    nets = tr.checkpoints()
    with TemporaryDirectory(prefix="resymbol-p3-transfer-") as td:
        tmp = Path(td)
        tr.build_forecasts("test", tmp, nets)
        tr.collect(tmp, nets)
        install_verified(tmp, target, expected)
    print("Verified transfer/confirmation/{forecasts,responses}.npz")


def rebuild_micro(force):
    import micro

    target = HERE / "models" / "micro_evidence"
    seals = read(target / "seals.json")
    expected = {
        "forecasts.npz": seals["forecasts"],
        "responses.npz": seals["responses"],
        "weights.npz": seals["weights"],
        "traces.npz": seals["traces"],
    }
    if not needs_rebuild(target, expected, force):
        print("models/micro_evidence .npz already verified; skipping")
        return
    print("Rebuilding models/micro_evidence/*.npz ...", flush=True)
    with TemporaryDirectory(prefix="resymbol-p3-micro-") as td:
        tmp = Path(td)
        micro.predict("confirm", tmp)
        micro.observe("confirm", tmp)
        install_verified(tmp, target, expected)
    print("Verified models/micro_evidence/{forecasts,responses,weights,traces}.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild even if archives already exist and match")
    args = parser.parse_args()
    rebuild_branches(args.force)
    rebuild_transfer(args.force)
    rebuild_micro(args.force)
    print("All Phase III confirmation .npz archives verified against committed SHA-256 seals.")


if __name__ == "__main__":
    main()
