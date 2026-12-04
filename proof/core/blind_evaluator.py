"""Evaluator-owned split, blind calls, sealing, scoring and evidence-based decisions."""

from dataclasses import dataclass
import itertools
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

import numpy as np

from inverse_id_schema import array_hash, public_view


def split_worlds(world_ids, sizes, seed):
    """Return indices grouped by independent world (including all shells/branches)."""
    ids = np.asarray(world_ids)
    groups = np.unique(ids)
    if ids.ndim != 1 or len(sizes) != 3 or min(sizes) <= 0 or sum(sizes) != len(groups):
        raise ValueError("train/calibration/test counts must partition all independent worlds")
    shuffled = np.random.default_rng(seed).permutation(groups)
    ends = np.cumsum(sizes)[:-1]
    return {name: np.flatnonzero(np.isin(ids, keys)) for name, keys in
            zip(("train", "calibration", "test"), np.split(shuffled, ends), strict=True)}


def rng_streams(seed):
    return {key: np.random.default_rng(stream) for key, stream in zip(
        ("train", "calibration", "test", "intervention"),
        np.random.SeedSequence(seed).spawn(4), strict=True)}


def check_prefix_stability(published_at, histories):
    """Compare previously published outputs on extensions of the same prefix.

    published_at(history, cut) returns the JSON-serializable output already
    released by cut, retaining its original release times and positions.
    """
    from inverse_id_schema import json_bytes
    sequences = [np.asarray(seq) for seq in histories]
    if len(sequences) < 2 or min(len(s) for s in sequences) < 2:
        raise ValueError("prefix checks require at least two nontrivial streams")
    for seq in sequences:
        for cut in range(1, len(seq)):
            reference = json_bytes(published_at(seq[:cut], cut))
            for extension in sequences:
                if len(extension) > cut and np.array_equal(extension[:cut], seq[:cut]):
                    if json_bytes(published_at(extension, cut)) != reference:
                        raise ValueError("future changed an already published prefix output")
    return True


def immutable_array(values):
    data = np.ascontiguousarray(values)
    if data.dtype.kind not in "biuf" or not np.isfinite(data).all():
        raise ValueError("predictions must be finite real numeric values")
    return np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)


@dataclass(frozen=True)
class SealedPrediction:
    values: np.ndarray
    structure: dict
    digest: str
    intervals: np.ndarray | None = None
    uncertainty_reason: str | None = None

    def verify(self):
        if self.digest != array_hash(self.values):
            raise ValueError("sealed prediction digest mismatch")


def fit_and_predict(candidate_file, train_data, request, *, timeout=60):
    """Run a standalone candidate file in two distinct fresh restricted directories.

    No labels, benchmarks or identifiers are staged. The fit process exits before
    the test request is staged. Fitted classes/functions may be defined at module
    scope. The evaluator transfers their pickle as opaque bytes; it never loads it.
    """
    train = public_view(train_data, training=True)
    req = public_view(request, training=False)
    expected = (len(req["obs"]), req["ops"].shape[1] - req["obs"].shape[1],
                train["targets"].shape[-1])
    if req["mask"].shape[-1] not in (1, expected[-1]):
        raise ValueError("request mask incompatible with public output dimensions")
    candidate = Path(candidate_file).resolve(strict=True)
    worker = Path(__file__).with_name("blind_worker.py").resolve()
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix="resymbol-fit-") as a:
        fit_stage = Path(a)
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "LANG")
               if key in os.environ}
        numeric_paths = {str(Path(spec.origin).resolve().parents[1]) for name in ("numpy", "scipy")
                         if (spec := importlib.util.find_spec(name)) is not None and spec.origin}
        env["RESYMBOL_NUMERIC_LIBS"] = os.pathsep.join(sorted(numeric_paths))
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def execute(stage, phase, data):
            shutil.copyfile(candidate, stage / "candidate.py")
            np.savez(stage / "public.npz", **data)
            # Pass only the worker filename and phase, never the candidate's
            # original directory or the evaluator's private dataset location.
            shutil.copyfile(worker, stage / "blind_worker.py")
            proc = subprocess.run([sys.executable, "-I", "-B", "blind_worker.py", phase],
                                  cwd=stage, env=env, capture_output=True,
                                  timeout=max(.001, deadline - time.monotonic()))
            if proc.returncode:
                raise ValueError(f"blind {phase} failed: " + proc.stderr[-4000:].decode("utf-8", "replace"))

        execute(fit_stage, "fit", train)
        with tempfile.TemporaryDirectory(prefix="resymbol-predict-") as b:
            stage = Path(b)
            shutil.copyfile(fit_stage / "model.bin", stage / "model.bin")
            execute(stage, "predict", req)
            values = immutable_array(np.load(stage / "prediction.npy", allow_pickle=False))
            if values.shape != expected:
                raise ValueError(f"wrong prediction dimensions: {values.shape} != {expected}")
            intervals = None
            if (stage / "intervals.npy").exists():
                intervals = immutable_array(np.load(stage / "intervals.npy", allow_pickle=False))
                if intervals.shape != (*expected, 2) or np.any(intervals[..., 0] > intervals[..., 1]):
                    raise ValueError("invalid prediction intervals")
            reason_file = stage / "reason.txt"
            reason = reason_file.read_text(encoding="utf-8") if reason_file.exists() else None
            structure = json.loads((stage / "structure.json").read_text(encoding="utf-8"))
            return SealedPrediction(values, structure, array_hash(values), intervals, reason)


def valid_entries(values, mask):
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite world/time/output targets")
    mask = np.asarray(mask)
    if mask.shape[:2] != values.shape[:2] or mask.ndim != 3 or not np.isin(mask, [0, 1]).all():
        raise ValueError("invalid evaluation mask")
    return np.broadcast_to(mask.astype(bool), values.shape)


def training_scale(targets, mask, scale_floor=.01, fixed_ranges=None):
    """Population scale on valid training entries; frozen ranges for constant/categorical channels."""
    y = np.asarray(targets, dtype=float)
    valid = valid_entries(y, mask)
    if not np.isfinite(scale_floor) or scale_floor <= 0 or not valid.any(axis=(0, 1)).all():
        raise ValueError("positive floor and covered training coordinates required")
    scale = np.array([y[..., j][valid[..., j]].std() for j in range(y.shape[-1])])
    scale = np.where(scale == 0, 1., np.maximum(scale, scale_floor))
    for j, value in (fixed_ranges or {}).items():
        if not 0 <= j < len(scale) or not np.isfinite(value) or value <= 0:
            raise ValueError("invalid prespecified range")
        scale[j] = value
    return scale


def mean_or_none(total, count):
    return float(total / count) if count else None


def score_predictions(seal, targets, mask, scale):
    seal.verify()
    y = np.asarray(targets, dtype=float)
    valid = valid_entries(y, mask)
    scale = np.asarray(scale, dtype=float)
    if (seal.values.shape != y.shape or scale.shape != (y.shape[-1],)
            or np.any(scale <= 0) or not np.isfinite(scale).all() or not valid.any()):
        raise ValueError("incompatible truth, scale, or empty test coverage")
    loss = np.where(valid, ((seal.values - y) / scale)**2, 0.)
    counts = valid.sum(axis=(1, 2))
    per = [mean_or_none(a, n) for a, n in zip(loss.sum(axis=(1, 2)), counts, strict=True)]
    step = [mean_or_none(a, n) for a, n in zip(loss.sum(axis=(0, 2)), valid.sum(axis=(0, 2)), strict=True)]
    return {"nrmse": float(np.sqrt(np.mean([v for v in per if v is not None]))),
            "trajectory_mse": per, "step_rmse": [None if v is None else v**.5 for v in step],
            "missing_fraction": float(1-valid.mean()), "uncovered_trajectories": int(sum(counts == 0)),
            "world_rows": len(per), "prediction_sha256": seal.digest}


def paired_gap(left_mse, right_mse, world_ids, *, seed=60493, resamples=4096, confidence=.95):
    """Paired world-cluster bootstrap interval for NRMSE(right) minus NRMSE(left)."""
    a, b = np.asarray(left_mse, dtype=float), np.asarray(right_mse, dtype=float)
    ids = np.asarray(world_ids)
    if (a.ndim != 1 or a.shape != b.shape or a.shape != ids.shape or resamples < 2
            or not 0 < confidence < 1 or np.any(a < 0) or np.any(b < 0)):
        raise ValueError("invalid paired bootstrap inputs")
    valid = np.isfinite(a)
    if np.isinf(a).any() or np.isinf(b).any() or not np.array_equal(valid, np.isfinite(b)):
        raise ValueError("candidates require identical mask coverage")
    groups, idx = np.unique(ids[valid], return_inverse=True)
    if len(groups) < 2:
        raise ValueError("at least two covered independent worlds are required")
    counts = np.bincount(idx)
    sa, sb = np.bincount(idx, weights=a[valid]), np.bincount(idx, weights=b[valid])
    draws = np.random.default_rng(seed).integers(len(groups), size=(resamples, len(groups)))
    denom = counts[draws].sum(axis=1)
    delta = np.sqrt(sb[draws].sum(axis=1)/denom) - np.sqrt(sa[draws].sum(axis=1)/denom)
    alpha = (1-confidence)/2
    return tuple(map(float, np.quantile(delta, (alpha, 1-alpha))))


def all_pair_intervals(scores, world_ids, *, seed=60493, resamples=4096, confidence=.95):
    """Ordinary and Bonferroni-adjusted intervals using the same paired draws."""
    pairs = list(itertools.combinations(sorted(scores), 2))
    if not pairs:
        raise ValueError("at least two candidates needed")
    adjusted = 1 - (1-confidence)/len(pairs)
    return {key: {pair: paired_gap(scores[pair[0]]["trajectory_mse"], scores[pair[1]]["trajectory_mse"],
                                   world_ids, seed=seed, resamples=resamples, confidence=level)
                  for pair in pairs}
            for key, level in (("ordinary", confidence), ("adjusted", adjusted))}


def save_predictions(path, seal):
    """Create a fresh scoring artifact. Refuse to reuse a previous run's file."""
    seal.verify()
    arrays = {"prediction": seal.values, "sha256": np.asarray(seal.digest),
              "structure": np.asarray(json.dumps(seal.structure, allow_nan=False))}
    if seal.intervals is not None:
        arrays["intervals"] = seal.intervals
    if seal.uncertainty_reason:
        arrays["uncertainty_reason"] = np.asarray(seal.uncertainty_reason)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def evaluate_row(candidates, train, request, open_truth, output_dir, *, fixed_ranges=None, timeout=60):
    """Seal every fit before open_truth() returns (targets, mask, private world IDs).

    output_dir must be a fresh row directory. Candidate names are opaque public
    IDs. Only the caller of this function handles the private source labels.
    """
    if len(candidates) < 2:
        raise ValueError("a row requires at least two candidates")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    seals, refs = {}, {}
    for number, (name, candidate) in enumerate(candidates.items()):
        seals[name] = fit_and_predict(candidate, train, request, timeout=timeout)
        refs[name] = directory / f"prediction-{number}.npz"
        save_predictions(refs[name], seals[name])
    scale = training_scale(train["targets"], train["mask"], fixed_ranges=fixed_ranges)
    targets, mask, world_ids = open_truth()
    scores = {name: score_predictions(prediction, targets, mask, scale) for name, prediction in seals.items()}
    return {"predictions": seals, "prediction_refs": refs, "scores": scores,
            "intervals": all_pair_intervals(scores, world_ids)}


@dataclass(frozen=True)
class Witness:
    """Evaluator-owned certificate. check reruns the public-domain identity or contradiction."""
    kind: str
    domain: str
    statement: str
    check: Callable[[], bool]

    def verify(self, allowed):
        if self.kind not in allowed or not self.domain.strip() or not self.statement.strip():
            raise ValueError("incomplete or inapplicable structural witness")
        if not self.check():
            raise ValueError(f"failed {self.kind} witness: {self.statement}")
        return {"kind": self.kind, "domain": self.domain, "statement": self.statement}


def decide(scores, gaps, *, delta=.02, epsilon=.01, absolute_limit=.05, exclusions=None,
           equivalence=None, mixed=None, positive_controls_passed=True):
    """No origin label. scores maps IDs to NRMSE, gaps maps sorted pairs to adjusted CIs.

    exclusions maps excluded IDs to all-parameter Witness objects, equivalence
    maps non-overlapping tuples of equivalent IDs to Witness objects on a common
    domain. mixed is (positions, Witness). No candidate-supplied certificates.
    """
    names = sorted(scores)
    if (len(names) < 2 or not all(np.isfinite(v) and v >= 0 for v in scores.values())
            or delta <= 0 or epsilon <= 0 or absolute_limit <= 0):
        raise ValueError("missing candidates, invalid scores or thresholds")
    pairs = list(itertools.combinations(names, 2))
    if set(gaps) != set(pairs):
        raise ValueError("decision requires every candidate pair")
    for lo, hi in gaps.values():
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("invalid paired interval")
    winner = min(names, key=scores.get)
    for other in names:
        if other != winner:
            lo, hi = gaps[tuple(sorted((winner, other)))]
            if (lo if winner < other else -hi) <= delta:
                winner = None
                break
    excluded = {}
    for name, witness in (exclusions or {}).items():
        if name not in scores:
            raise ValueError("unknown exclusion target")
        excluded[name] = witness.verify({"all_parameters_contradiction", "global_error_lower_bound"})
    compatible = sorted(set(names) - excluded.keys())
    equivalent_sets = []
    witnessed = set()
    for group, witness in (equivalence or {}).items():
        members = set(group)
        if len(members) < 2 or not members <= set(compatible) or members & witnessed:
            raise ValueError("conflicting, empty or overlapping equivalence set")
        evidence = witness.verify({"state_transform", "equal_law", "finite_exhaustion"})
        precise = all(scores[name] < absolute_limit for name in members)
        close = all(-epsilon <= gaps[pair][0] <= gaps[pair][1] <= epsilon
                    for pair in itertools.combinations(sorted(members), 2))
        if precise and close:
            witnessed.update(members)
            equivalent_sets.append({"members": sorted(members), "evidence": evidence})
    segments = None
    if mixed:
        positions, witness = mixed
        if not isinstance(positions, dict) or len(positions) < 2:
            raise ValueError("mixed verdict needs two distinct localized mechanisms")
        segment_sets = {}
        for position, value in positions.items():
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, (list, tuple, set, frozenset)) or not value or not set(value) <= set(names):
                raise ValueError("unknown segment mechanism")
            segment_sets[position] = sorted(set(value))
        if set.intersection(*(set(s) for s in segment_sets.values())):
            raise ValueError("a common family remains compatible with every segment")
        segments = {"positions": segment_sets, "evidence": witness.verify({"localized_intervention"})}
    if not positive_controls_passed:
        raise ValueError("positive interface controls failed")
    if segments is not None:
        verdict = "mixed"
    elif equivalent_sets:
        verdict = "observationally_equivalent"
    elif len(compatible) == 1 and scores[compatible[0]] < absolute_limit:
        verdict = "identified"
    elif not compatible:
        verdict = "out_of_family"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "benchmark_winner": winner if winner and scores[winner] < absolute_limit else None,
            "compatible": compatible, "equivalence_blocks": equivalent_sets,
            "unresolved": sorted(set(compatible)-witnessed) if verdict != "identified" else [],
            "excluded": excluded, "segments": segments}
