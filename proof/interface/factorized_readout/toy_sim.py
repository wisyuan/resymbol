"""Paired position and factor interventions with independent train/calibration/test draws."""

import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
from benchmark_views import split_summary
from blind_evaluator import check_prefix_stability, rng_streams
from interface_diagnostics import eval_factor_separation, validate_interface_metrics
from inverse_id_schema import SCHEMA_VERSION, protocol_hash
from frontend import calibration_data, encode_shell, fit_frontend, transform_prefix


def experiment(train, worlds, streams, *, gate, mixing):
    settings = dict(gate=gate,mixing=mixing,noise=.0001)
    calibration = calibration_data(train,rng=streams["train"],calibration_rng=streams["calibration"],**settings)
    front = fit_frontend(calibration)
    assert front["status"] == "additive"
    tol = front["interaction_tolerance"]
    assert front["available"] == ([False,False,False,True] if gate else [True]*4)
    spill_raw, spill_fitted, correct = [],[],[]
    fake, irrelevant, random_target = [],[],[]
    labels = streams["intervention"].permutation(np.tile([-1.,1.],len(worlds)//2))
    blank_stable = []
    for i, original in enumerate(worlds):
        x = original.copy()
        j = len(x)//2
        x[j] = (-1.)**i
        def expose(z):
            return encode_shell(z[None,:],rng=streams["test"],**settings)[0]
        def decode(pub):
            emission = transform_prefix(front,pub)
            assert emission["status"] == "ok" and len(emission["events"]) == 1
            return np.array(emission["events"][0]["value"])
        def intervention_response(z):
            # A write is issued immediately before physical position 2. Only
            # acquisitions following that time may depend on the new state.
            modified = expose(z)
            modified["obs"][0] = baseline["obs"][0]
            preserved = np.max(abs(modified["obs"][1:3]-baseline["obs"][1:3])) <= tol
            new_b = decode(modified)[j]
            return preserved, new_b
        baseline = expose(x)
        old_b = decode(baseline)[j]
        perturbed = x.copy()
        perturbed[0] += 1.
        foreground = expose(perturbed)
        spill_raw.append(abs(foreground["obs"][3,j]-baseline["obs"][3,j]))
        spill_fitted.append(abs(decode(foreground)[j]-old_b))
        changed = x.copy()
        changed[j] *= -1
        preserved, new_b = intervention_response(changed)
        # At ungated positions 2,3 a background write can be seen immediately.
        blank_stable.append(preserved)
        correct.append((preserved == gate) and np.sign(new_b) == -np.sign(old_b))
        same, same_b = intervention_response(x)
        fake.append(same and np.sign(same_b) == -np.sign(old_b))
        other = x.copy()
        other[j+1] += 2
        _, other_b = intervention_response(other)
        irrelevant.append(np.sign(other_b) == -np.sign(old_b))
        random_target.append(np.sign(new_b) == labels[i])
    cells = np.asarray(front["factorial_cells"])[:,3,:]
    measured = eval_factor_separation(spill_raw,spill_fitted,correct,four_cells=cells,interaction_tolerance=tol)
    if mixing:
        assert measured["factored_spillover"] < measured["raw_mixed_spillover"]/4
    else:
        assert measured["raw_mixed_spillover"] < tol
    assert not measured["detectable_interaction"] and measured["cross_pos_intervention_acc"] >= .95
    assert not any(fake) and not any(irrelevant) and .1 <= np.mean(random_target) <= .9
    assert validate_interface_metrics(measured)
    return {**measured, "calibration_rank_by_position":front["available"], "position_gate":gate,
            "channel_mixing":mixing, "positions_2_and_3_preserved_rate":float(np.mean(blank_stable)),
            "sham_flip_rate":float(np.mean(fake)), "irrelevant_channel_flip_rate":float(np.mean(irrelevant)),
            "random_target_accuracy":float(np.mean(random_target))}, front


def run(seed):
    streams = rng_streams(seed)
    x = streams["train"].uniform(-2,2,size=(256,8))
    worlds = streams["test"].uniform(-1,1,size=(32,8))
    arms = {}
    for gate in (False,True):
        for mixing in (False,True):
            result, front = experiment(x,worlds,streams,gate=gate,mixing=mixing)
            arms[f"gate_{int(gate)}_mix_{int(mixing)}"] = result
    assert front["status"] == "additive"
    public, _ = encode_shell(worlds[:3],mixing=True,gate=True)
    altered = public["obs"].copy()
    altered[4:] += 5
    def releases(series, cut):
        prefix = {k:(series if k=="obs" else v[:len(series)]) for k,v in public.items()}
        return [e for e in transform_prefix(front,prefix)["events"] if e["published_at"] < cut]
    assert check_prefix_stability(releases,[public["obs"],altered])
    occluded, _ = encode_shell(worlds[:1],mixing=True,gate=True,occluded=True)
    assert transform_prefix(front,occluded)["status"] == "unknown"
    models = []
    for noise in (.0001,.45):
        cal = calibration_data(x,interaction=1.,noise=noise,rng=streams["train"],
                               calibration_rng=streams["calibration"])
        models.append(fit_frontend(cal))
    low, high = models
    assert low["status"] == "interaction" and high["status"] == "unknown"
    assert transform_prefix(low,public)["status"] == "unknown" and transform_prefix(high,public)["status"] == "unknown"
    return {**arms["gate_1_mix_1"], "seed":seed, "arms":arms,
            "product_control":{"decision":low["status"], "contrast":low["interaction"][3],
                               "tolerance":low["interaction_tolerance"],"foreground_effects_at_b0_b1":
                               [e[3] for e in low["conditional_foreground"]]},
            "masked_interaction":{"decision":high["status"],"tolerance":high["interaction_tolerance"],
                                  "contrast":high["interaction"][3]},
            "online_prefix_stable":True,"occluded_status":"unknown",
            "split_summary":split_summary({k:[f"{seed}-{k}-{i}" for i in range(n)]
                                           for k,n in (("train",256),("calibration",64),("test",32))})}


def main():
    seeds = [42,1729,65537]
    rows = [run(s) for s in seeds]
    metrics = {**rows[0], "schema_version":SCHEMA_VERSION, "run_id":os.environ.get("RESYMBOL_RUN_ID") or uuid.uuid4().hex,
               "protocol_hash":protocol_hash(),"seeds":seeds,"per_seed":rows}
    (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"seeds":seeds,"cross_pos":[r["cross_pos_intervention_acc"] for r in rows],
                      "spillover":[r["factored_spillover"] for r in rows]}))


if __name__ == "__main__":
    main()
