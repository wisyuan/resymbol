"""Run a standalone identification benchmark without loading its truth into a candidate."""

import importlib.util
import json
import os
from pathlib import Path
import uuid

import numpy as np

from benchmark_views import frozen_config, split_summary
from blind_evaluator import fit_and_predict, rng_streams, score_predictions, training_scale
from inverse_id_schema import protocol_hash, public_view, validate_id_metrics


def benchmark_module(path):
    spec = importlib.util.spec_from_file_location("private_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_public_boundary(request):
    """A test target passed as request metadata must fail before launching a candidate."""
    try:
        public_view({**request, "test_y": request["obs"]}, training=False)
    except ValueError:
        return {"expected": "public request rejects test_y", "measured": "ValueError", "passed": True}
    raise AssertionError("accepted test target in public request")


def run_identification(candidate_path, branch_id):
    """Called only by the direct CLI of inverse_id.py.

    The evaluator-owned benchmark exports generate_benchmark_dataset(config,rngs)
    and evaluate_identification(data, sealed_prediction, scores, scale, config,rngs).
    Data fields are train, calibration, request, targets, world_ids and optional
    fixed_ranges/private fields. The second function measures parameter recovery,
    costs and branch-specific negative controls. Its evidence is retained per seed.
    """
    candidate = Path(candidate_path).resolve()
    folder = candidate.parent
    benchmark = benchmark_module(folder / "benchmark.py")
    config = frozen_config()
    run_id = os.environ.get("RESYMBOL_RUN_ID") or uuid.uuid4().hex
    rows, arrays = [], {}
    for seed in config["seeds"]:
        rngs = rng_streams(seed)
        cfg = {**config, "seed": seed}
        data = benchmark.generate_benchmark_dataset(cfg, rngs)
        summary = split_summary(data["world_ids"])
        for split in ("train", "calibration", "test"):
            if summary[split]["worlds"] < config["splits"][split]:
                raise ValueError(f"{branch_id} {split} has too few independent worlds")
            view = data["request" if split == "test" else split]
            if len(view["obs"]) != summary[split]["trajectories"]:
                raise ValueError(f"{branch_id} {split} world keys do not match trajectory count")
        train, request = data["train"], data["request"]
        public_view(data["calibration"], training=True)
        sealed = fit_and_predict(candidate, train, request, timeout=config["budget"]["fit_cpu_seconds"])
        prefix = request["obs"].shape[1]
        if (prefix != config["public_view"]["prefix"] or
                request["ops"].shape[1] - prefix != config["public_view"]["horizon"]):
            raise ValueError("in-family baseline requires the registered prefix and horizon")
        mask = request["mask"][:, prefix:]
        scale = training_scale(train["targets"], train["mask"], fixed_ranges=data.get("fixed_ranges"))
        scored = score_predictions(sealed, data["targets"], mask, scale)
        measured = benchmark.evaluate_identification(data, sealed, scored, scale, cfg, rngs)
        controls = {**measured["negative_controls"], "protocol_failure": [assert_public_boundary(request)]}
        row = {**measured, "negative_controls": controls, "schema_version": config["schema_version"],
               "run_id": run_id, "protocol_hash": protocol_hash(), "seed": seed, "branch_id": branch_id,
               "prediction_ref": f"predictions.npz#seed_{seed}", "split_summary": summary,
               "in_family_rollout_nrmse": scored["nrmse"], "scores": scored,
               "identified_structure": sealed.structure}
        validate_id_metrics(row)
        if scored["nrmse"] >= config["statistics"]["absolute_nrmse"] or scored["uncovered_trajectories"]:
            raise AssertionError(f"{branch_id} seed {seed}: in-family NRMSE/coverage failed: {scored}")
        arrays[f"seed_{seed}"] = sealed.values
        arrays[f"targets_{seed}"] = data["targets"]
        arrays[f"scale_{seed}"] = scale
        arrays[f"mask_{seed}"] = mask
        arrays[f"worlds_{seed}"] = np.asarray(data["world_ids"]["test"], dtype=str)
        rows.append(row)
    result = {**rows[0], "seeds": config["seeds"], "seed_results": rows}
    result["prediction_ref"] = "predictions.npz"
    result["in_family_rollout_nrmse"] = float(np.sqrt(np.mean(
        [loss for row in rows for loss in row["scores"]["trajectory_mse"]])))
    np.savez_compressed(folder / "predictions.npz", **arrays)
    (folder / "id_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                       allow_nan=False) + "\n", encoding="utf-8")
    print(f"{branch_id} NRMSE={result['in_family_rollout_nrmse']:.6g}, {len(rows)} independent seeds")
    return result
