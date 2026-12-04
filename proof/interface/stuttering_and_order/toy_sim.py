"""Fit public event frontends and compare free rollouts at four common logical endpoints."""

import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
from blind_evaluator import check_prefix_stability, rng_streams
from benchmark_views import split_summary
from interface_diagnostics import eval_pseudo_b5_check, score_boundaries, validate_interface_metrics
from inverse_id_schema import SCHEMA_VERSION, protocol_hash
from frontend import calibration_pairs, encode_shell, fit_frontend, transform_prefix


def gains(x, y):
    x, y = np.concatenate(x), np.concatenate(y)
    return float(np.dot(x,y)/np.dot(x,x))


def fit_forecasts(initials, frontend, rng):
    before, after = {s:[] for s in ("raw","aligned","random")}, {s:[] for s in ("raw","aligned","random")}
    for x in initials:
        path = (x*2.**np.arange(5))[:,None]
        public, _ = encode_shell(path, repeats=[1,3,2,3,2])
        aligned = transform_prefix(frontend, public)
        random_indices = np.r_[0,np.sort(rng.choice(np.arange(1,10),3,replace=False)),10]
        observations = {"raw":public["obs"][:,0], "aligned":np.array([e["value"][0] for e in aligned["events"]]),
                        "random":public["obs"][random_indices,0]}
        for k, values in observations.items():
            before[k].append(values[:-1])
            after[k].append(values[1:])
    return {k:gains(before[k],after[k]) for k in before}


def history_control(worlds):
    signs = np.tile([-1.,1.], len(worlds))
    full = np.column_stack((signs, np.repeat(worlds,2), np.zeros(len(signs))))
    truncated = full[:,1:]
    target = np.repeat(signs[:,None],4,axis=1)
    assert np.array_equal(truncated[::2], truncated[1::2])
    # Matched histories have opposite outputs for the same future operation.
    joint = ((target[::2]+target[1::2])/2)
    worst = np.maximum(abs(joint-target[::2]), abs(joint-target[1::2]))
    expanded = np.repeat(full[:, :1],4,axis=1)
    error = np.mean(worst,axis=0)
    result = eval_pseudo_b5_check(error,error)
    assert np.min(worst) >= 1 and np.array_equal(expanded,target) and not result["is_pseudo_b5"]
    return {"collision_pairs":len(worlds), "identical_prefix":True, "common_worst_absolute_error":float(worst.min()),
            "expanded_history_max_error":float(np.max(abs(expanded-target))), "is_pseudo_b5":result["is_pseudo_b5"]}


def run(seed):
    streams = rng_streams(seed)
    initials = {split:streams[split].uniform(.5,1.5,n) for split,n in
                (("train",256),("calibration",64),("test",32))}
    frontend = fit_frontend(calibration_pairs(initials["train"][:,None], noise=.002, rng=streams["train"]))
    validation = calibration_pairs(initials["calibration"][:,None], noise=.002, rng=streams["calibration"])
    calibration_change = np.linalg.norm(np.diff(validation["obs"],axis=1),axis=-1)
    assert calibration_change.max() < frontend["threshold"]
    fitted = fit_forecasts(initials["train"], frontend, streams["train"])
    errors = {k:[] for k in fitted}
    total = dict(matched=0, proposed=0, actual=0)
    published, cuts = [], []
    for x in initials["test"]:
        path = (x*2.**np.arange(5))[:,None]
        public, truth = encode_shell(path, repeats=[1,3,2,3,2])
        baseline = transform_prefix(frontend, public)
        b = score_boundaries(baseline["boundaries"],truth["boundaries"],tolerance=0)
        for k in total:
            total[k] += b[k]
        for k, coefficient in fitted.items():
            errors[k].append(abs(x*coefficient**np.arange(1,5)-path[1:,0]))
        cuts = baseline["boundaries"]
        published = [e["published_at"] for e in baseline["events"][1:]]
    raw, aligned, random = (np.mean(errors[k],axis=0) for k in ("raw","aligned","random"))
    pseudo = eval_pseudo_b5_check(raw,aligned, noise_floor=frontend["threshold"])
    score = {**total, "precision":total["matched"]/total["proposed"], "recall":total["matched"]/total["actual"],
             "mean_localization_error":0. if total["matched"] else None}
    assert pseudo["is_pseudo_b5"] and random.mean() > aligned.mean()+frontend["threshold"]
    weak = np.array([[0.],[1.],[1.+frontend["threshold"]/10],[3.],[4.]])
    weak_public, truth = encode_shell(weak, repeats=[1,3,2,3,2])
    weak_result = transform_prefix(frontend,weak_public)
    weak_score = score_boundaries(weak_result["boundaries"],truth["boundaries"])
    assert weak_score["recall"] < 1 and weak_result["status"] == "unknown"
    idle_score = score_boundaries([],truth["boundaries"])
    assert idle_score["recall"] == 0
    reference = np.arange(5.)[:,None]
    reverse, _ = encode_shell(reference, mode="reverse")
    without_plan, _ = encode_shell(reference, mode="reverse", planning=False)
    predicted = transform_prefix(frontend,reverse)
    assert [e["value"] for e in predicted["events"]] == reference.tolist()
    assert all(e["published_at"] == 4 for e in predicted["events"])
    assert transform_prefix(frontend,without_plan)["status"] == "unknown"
    # Suffix perturbation changes neither the terminal direction nor the past stream.
    for mode in ("normal","reverse","stutter"):
        public, _ = encode_shell(reference, mode=mode,repeats=[1,3,2,3,2])
        physical = public["obs"]
        altered = physical.copy()
        altered[-3:] += 7
        def releases(series, cut):
            prefix = {k:(series if k == "obs" else v[:len(series)]) for k,v in public.items()}
            return [e for e in transform_prefix(frontend,prefix)["events"] if e["published_at"] < cut]
        check_prefix_stability(releases,[physical,altered])
    micro_transitions = 10*len(initials["test"])
    result = {**pseudo, "seed":seed, "boundaries":cuts, "published_at":published, "boundary_score":score,
              "micro_transitions":micro_transitions, "stuttering_ratio":1-total["proposed"]/micro_transitions,
              "calibration_threshold":frontend["threshold"], "forecast_gain":fitted,
              "endpoint_absolute_errors":{"raw":raw.tolist(),"aligned":aligned.tolist(),"random":random.tolist()},
              "reverse_publication_latency_microsteps":[e["published_at"]-e["sensor_index"] for e in predicted["events"]],
              "missing_planning":"unknown", "weak_change":weak_score, "all_stutter":idle_score,
              "history_positive":history_control(initials["test"]), "prefix_suffix_stability":True,
              "split_summary":split_summary({k:[f"{seed}-{k}-{i}" for i in range(len(v))] for k,v in initials.items()})}
    assert score["precision"] >= .9 and score["recall"] >= .9 and result["stuttering_ratio"] >= .5
    assert validate_interface_metrics(result)
    return result


def main():
    seeds = [42,1729,65537]
    rows = [run(s) for s in seeds]
    metrics = {**rows[0], "schema_version":SCHEMA_VERSION, "run_id":os.environ.get("RESYMBOL_RUN_ID") or uuid.uuid4().hex,
               "protocol_hash":protocol_hash(), "seeds":seeds, "per_seed":rows}
    (HERE/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"seeds":seeds, "raw_mean":[r["raw_mean_error"] for r in rows],
                      "aligned_mean":[r["aligned_mean_error"] for r in rows]}))


if __name__ == "__main__":
    main()
