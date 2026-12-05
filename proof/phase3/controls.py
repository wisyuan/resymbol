"""Prospective calibration, acquisition, blind prediction and independent replay of P18/P19."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from control_model import BLOCKS, VIEWS, diagnostic, execute_future, fit, inputs, predict, request, transition
from control_score import binomial, blind_score, gap_interval, interval, reveal, score, tv
from phase3_io import HERE, check_release, digest, read, write
from reference_panel import build, numbers

PROTOCOL = read(HERE/"protocol.json")
CFG = PROTOCOL["information_controls"]


def sample(kind, split):
    seed = np.random.SeedSequence([CFG["seeds"][split],CFG["challenges"].index(kind)])
    return inputs(np.random.default_rng(seed), CFG["worlds"][split])


def make_msg(which, kind, policy, rule, masks, actions, panel):
    sensor, blocks = diagnostic(kind,policy,rule,masks,keep=VIEWS[which])
    return request(which,sensor,blocks,actions,panel)


def audit_support(kind, policy, view, model, panel):
    # Enumerate every allowed two-time mask, for both rules. The registered schedule
    # always has four odd prefixes; permutations of those times preserve squared loss.
    all_masks = np.array(list(product((0,1),repeat=4)),dtype=np.uint8).reshape(-1,2,2)
    acts = np.ones((len(all_masks),8),dtype=np.uint8)
    support = []
    for bit in (0,1):
        rule = np.full(len(acts),bit,dtype=np.uint8)
        msg = make_msg(view,kind,policy,rule,all_masks,acts,panel)
        y = execute_future(rule,acts)
        p = predict(msg,model)
        mse = ((p[:,1]-p[:,0] - (y[:,1].astype(float)-y[:,0]))**2).mean(axis=1)
        if not np.allclose(mse,mse[0],rtol=0,atol=1e-14):
            raise ValueError(f"support depends on nuisance masks: {kind}/{policy}/{view}")
        support.append(float(mse[0]))
    return support


def remote_predict(msg, model):
    with tempfile.TemporaryDirectory(prefix="phase3-view-") as tmp:
        stage = Path(tmp)
        for name in ("control_model.py", "control_worker.py"):
            shutil.copyfile(HERE/name,stage/name)
        shutil.copyfile(HERE.parent/"core"/"blind_worker.py",stage/"blind_worker.py")
        np.savez(stage/"request.npz",**msg)
        write(stage/"model.json",model)
        env = {k:os.environ[k] for k in ("SYSTEMROOT","WINDIR","PATH") if k in os.environ}
        env.update(OPENBLAS_NUM_THREADS="1", RESYMBOL_NUMERIC_LIBS=str(Path(np.__file__).resolve().parents[1]))
        subprocess.run([sys.executable,"-I","-B","control_worker.py"],cwd=stage,env=env,
                       capture_output=True,check=True,timeout=60)
        return np.load(stage/"prediction.npy",allow_pickle=False)


def negative_controls(panel):
    rule, masks, actions = sample("shares","calibration")
    msg = make_msg("F","shares","I0",rule,masks,actions,panel)
    model = fit(msg,rule)
    base = predict(msg,model)
    shuffled = {k:v[:,::-1] if k in BLOCKS else v for k,v in msg.items()}
    wrong_time = predict(shuffled,model)
    zero = np.zeros_like(rule)
    one = np.ones_like(rule)
    def bit(donor):
        _, blocks = diagnostic("exchange_gate","I2",rule,masks,swapped=donor)
        return blocks["a"][:,-1]^blocks["b"][:,-1]^blocks["c"][:,-1]
    sham = bit(zero)
    patched = bit(one)
    hidden_baseline = diagnostic("shares","I0",rule,masks)
    # An invertible change of representation of the two random mask coordinates.
    recoded = dict(msg)
    recoded["a"],recoded["b"] = msg["b"] ^ 1, msg["a"] ^ 1
    replay = diagnostic("shares","I0",rule,masks)
    polluted = dict(msg, future=execute_future(rule, actions))
    rejected = False
    try:
        predict(polluted,model)
    except ValueError:
        rejected = True
    # Perfectly predictive training watermark. On an independent shell its value is noise.
    rng = np.random.default_rng(CFG["seeds"]["calibration"]+4)
    decoy = rng.integers(2,size=len(rule),dtype=np.uint8)
    state = np.zeros((len(rule),2),dtype=np.uint8)
    wm_train = request("V_a",state,{"a":np.column_stack((zero,rule))},actions,panel)
    wm_test = request("V_a",state,{"a":np.column_stack((zero,decoy))},actions,panel)
    wm = fit(wm_train,rule)
    wrong_donor = np.roll(one * rule,1)
    sm = request("S",state,{},actions,panel)
    truth = execute_future(rule, actions)
    private_perturbed = truth[::-1].copy()
    unchanged_prediction = remote_predict(msg,model)
    # An inactive tensor is perturbed before publication through the allowlist.
    raw = {**replay[1], "unused":rng.normal(size=(len(rule),64))}
    clean = request("F",replay[0],raw,actions,panel)
    raw["unused"] *= -10
    noisy = request("F",replay[0],raw,actions,panel)
    result = {
        "hook_replay_identical":all(np.array_equal(hidden_baseline[1][k],replay[1][k]) for k in BLOCKS),
        "future_field_rejected":rejected, "private_permutation_prediction_identical":bool(np.array_equal(base,unchanged_prediction)),
        "private_permutation_rescore_changes":bool(not np.array_equal(truth,private_perturbed) and np.mean((base-private_perturbed)**2)>0),
        "train_watermark_accuracy":float(np.mean(predict(wm_train,wm).max(axis=(1,2))==rule)),
        "unseen_watermark_accuracy":float(np.mean(predict(wm_test,wm).max(axis=(1,2))==rule)),
        "metadata_only_unique_rule_forecasts":int(len(np.unique(predict(sm,fit(sm,rule)).max(axis=(1,2))))),
        "shuffled_time_rmse":float(np.sqrt(np.mean((wrong_time[:,1]-base[:,1])**2))),
        "sham_no_change":bool(np.array_equal(sham,zero)), "matched_donor_agrees_with_public_reset":bool(np.array_equal(patched,transition(zero,rule,one,one))),
        "wrong_donor_mismatch":float(np.mean(wrong_donor!=patched)), "invertible_gauge_exact":bool(np.array_equal(base,predict(recoded,model))),
        "unused_tensor_prediction_identical":bool(np.array_equal(predict(clean,model),predict(noisy,model))),
        "full_coverage":int(len(rule)), "finite_transcript_mass_per_rule":16}
    if not all(v for v in result.values() if isinstance(v,bool)) or not (.35<result["unseen_watermark_accuracy"]<.65
            and result["shuffled_time_rmse"]>.2 and result["wrong_donor_mismatch"]>.3
            and result["metadata_only_unique_rule_forecasts"]==1 and result["train_watermark_accuracy"]==1):
        raise ValueError(f"control validation failed: {result}")
    return result


def run(split, panel):
    lock = check_release() if split == "test" else "development"
    directory = HERE/"controls"/split
    directory.mkdir(exist_ok=True, parents=True)
    manifests, supports, models, forecasts, checkpoints = {}, {}, {}, {}, {}
    opaque = dict(zip(CFG["challenges"],np.random.default_rng(CFG["seeds"][split]+941).permutation(
        [f"case{i:02d}" for i in range(len(CFG["challenges"]))]).tolist()))
    laws = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {}
        for kind in CFG["challenges"]:
            case = opaque[kind]
            training = sample(kind,"train")
            rule,masks,actions = sample(kind,split)
            checkpoints[case+"_masks"] = masks
            checkpoints[case+"_actions"] = actions
            for policy in CFG["interventions"]:
                sensor, blocks = diagnostic(kind,policy,rule,masks)
                checkpoints[case+"_"+policy] = np.stack([sensor,*(blocks[k] for k in BLOCKS)],axis=2)
                for view in VIEWS:
                    key = f"{case}-{policy}-{view}"
                    train_msg = make_msg(view,kind,policy,*training,panel)
                    model = fit(train_msg,training[0])
                    models[key] = model
                    supports[key] = audit_support(kind,policy,view,model,panel)
                    laws[key] = tv(kind,policy,view)
                    msg = make_msg(view,kind,policy,rule,masks,actions,panel)
                    manifests[key] = {f:list(x.shape) for f,x in msg.items()}
                    if split == "test":
                        jobs[key] = pool.submit(remote_predict,msg,model)
                    else:
                        forecasts[key] = predict(msg,model)
        write(directory/"models.json",models)
        for key, result in jobs.items():
            forecasts[key] = result.result()
    np.savez_compressed(directory/"forecasts.npz",**forecasts)
    seal = {"stage":"forecasts_locked","sha256":digest(directory/"forecasts.npz")}
    write(directory/"forecast_lock.json",seal)
    targets = {}
    for kind in CFG["challenges"]:
        rule,_,actions = sample(kind,split)
        targets[opaque[kind]] = execute_future(rule,actions)
    np.savez_compressed(directory/"targets.npz",**targets)
    np.savez_compressed(directory/"diagnostic_traces.npz",**checkpoints)
    manifest = {"split":split,"release_sha256":lock,"order":[seal,{"stage":"private_response_generated","sha256":digest(directory/"targets.npz")}],
                "files":{name:digest(directory/name) for name in ("forecasts.npz","forecast_lock.json","models.json","targets.npz","diagnostic_traces.npz")},
                "view_schema":manifests,"conditional_mse":supports,"transcript_tv":laws,
                "tensor_axes":["world","diagnostic event","public sensor, a, b, c"],
                "dtype":"uint8; candidate requests use float64 phase-II panel",
                "mask":"all two diagnostic events and eight registered scored horizons valid"}
    write(directory/"manifest.json",manifest)
    anonymous = blind_score(directory,PROTOCOL)
    write(directory/"decision_lock.json",anonymous)
    write(directory/"source_reveal.json",{"decision_lock":digest(directory/"decision_lock.json"),
          "cases":{case:kind for kind,case in opaque.items()}})
    rows = reveal(directory,anonymous,PROTOCOL)
    write(directory/"scores.json",rows)
    return rows


def power(pilot):
    alpha = PROTOCOL["global_familywise_alpha"]/PROTOCOL["bonferroni_capacity"]
    n = CFG["worlds"]["test"]
    rng = np.random.default_rng(CFG["seeds"]["power"])
    draws = 4000
    effects = {}
    covered = np.ones(draws,dtype=bool)
    for kind in CFG["challenges"]:
        c = int(sample(kind,"pilot")[0].sum())
        prior = c/CFG["worlds"]["pilot"]
        counts = rng.binomial(n,prior,size=draws)
        pm = sample(kind,"train")[0].mean()
        poor = np.array([pm**2,(1-pm)**2])/2
        ok = True
        for k in np.unique(counts):
            bounds = binomial(int(k),n,alpha)
            covered[counts==k] &= bounds[0]<=prior<=bounds[1]
            ok &= (gap_interval(poor,[0.,0.],bounds)[0]>.02 and interval(poor,bounds)[0]>.05 and
                   gap_interval([0.,0.],[0.,0.],bounds)==[0.,0.] and binomial(n,n,alpha)[0]>.95)
        effects[kind] = {"pilot_rule_prevalence":prior,"training_constant":float(pm),"all_simulated_gates_passed":bool(ok)}
    # Allocate the same draws over all dependent cells of each fixture; repeated
    # identical statistics spend no extra information but retain the global correction.
    return {"component":"finite information controls","paired_worlds":n,"fixed_measurement_maps":len(effects),
            "pilot_worlds_per_map":CFG["worlds"]["pilot"],"population":"fixed learned adapter; independent worlds",
            "monte_carlo_runs":draws,"simultaneous_prevalence_coverage_observed":float(covered.mean()),
            "joint_minimum_effect_and_equivalence_power":float(all(v["all_simulated_gates_passed"] for v in effects.values())),
            "power_mc_lower_95":binomial(draws,draws,.05)[0] if all(v["all_simulated_gates_passed"] for v in effects.values()) else 0.,
            "target":.90,"conditional_effects":effects,"pilot_rows":len(pilot),
            "noise_model":"exact binary sensor, four odd forecast steps; Bernoulli mixing prevalence from independent pilot"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","confirm","rescore"))
    args = parser.parse_args()
    if args.stage=="pilot":
        panel = build(CFG["seeds"]["calibration"])
        write(HERE/"public_panel.json",panel)
        vector = numbers(panel)
        write(HERE/"controls"/"negative_controls.json",negative_controls(vector))
        rows = run("pilot",vector)
        write(HERE/"controls"/"power.json",power(rows))
        sample_args = sample("shares","pilot")
        msg = make_msg("V_ab","shares","I0",*sample_args,vector)
        write(HERE/"controls"/"request_example.json",{k:(x[:1].tolist() if k!="summary" else
              {"shape":list(x.shape),"values":"../public_panel.json + ../public_panel_forecasts.npz in reference_panel.numbers order"})
              for k,x in msg.items()})
    elif args.stage=="confirm":
        rows = run("test",numbers(read(HERE/"public_panel.json")))
    else:
        rows = score(HERE/"controls"/"test",PROTOCOL)
        if rows != read(HERE/"controls"/"test"/"scores.json"):
            raise ValueError("archived results differ from independent rescoring")
    print({key:row["verdict"] for key,row in rows.items()})
