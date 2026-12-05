"""Prospective power, register replay and archive checks for the synthetic P23 study."""
import json
import sys

import numpy as np
from scipy.stats import t

from evidence import ROOT, Reader, SPEC, TAIL, dump, exact_count, file_digest, world_mse
from micro_models import Network, roll


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock_contents():
    sys.path.insert(0,str(ROOT.parent))
    from phase3_io import check_release
    names = ["spec.json","micro.py","micro_models.py","micro_audit.py","evidence.py",
             "micro_pilot/weights.npz","micro_pilot/forecast_seal.json","micro_pilot/results.json",
             "micro_pilot/power.json","micro_pilot/replay.json"]
    return {"global_release":check_release(),"stage":"fixed before the toy confirmation",
            "files":{name:file_digest(ROOT/name) for name in names}}


def freeze():
    path = ROOT/"micro_release.json"
    current = lock_contents()
    if path.exists():
        check_lock()
    else:
        if (ROOT/"micro_evidence/seals.json").exists():
            raise ValueError("pre-existing confirmation")
        dump(path,current)
    return file_digest(path)


def check_lock():
    if load(ROOT/"micro_release.json") != lock_contents():
        raise ValueError("toy protocol, code, checkpoint weights or pilot changed")


def restore(weights, mode, seed, label):
    net = Network(mode,seed if label=="net" else seed+733)
    prefix = f"{mode}/{seed}/{label}/"
    net.hidden, net.bias, net.chart = (weights[prefix+k] for k in ("features","bias","chart"))
    net.output = [weights[prefix+"out0"],weights[prefix+"out1"]]
    return net


def audit_traces(stage, out):
    from micro import conditions, key, BLOCKS, VIEWS, read
    traces = Reader(out/"traces.npz")
    fs = Reader(out/"forecasts.npz")
    ws = Reader(out/"weights.npz")
    ys = Reader(out/"responses.npz")
    inventory = load(out/"checkpoint_inventory.json")
    if stage=="confirm" and file_digest(out/"weights.npz")!=file_digest(ROOT/"micro_pilot/weights.npz"):
        raise ValueError("fixed weights changed across splits")
    view_rows, examples, checked_inputs, count = 0,{},set(),0
    for split, mode, seed, size in conditions(stage):
        tag = key(split,mode,seed,size)
        x, actions, idx = (traces[tag+"/"+k] for k in ("receiver","actions","coordinate"))
        checked_inputs.update(tag+"/"+k for k in ("receiver","actions","coordinate"))
        model, cand = (restore(ws,mode,seed,k) for k in ("net","candidate"))
        decoder = ws[f"{mode}/{seed}/decoder"]
        prior = .5 if mode=="B3" else 0.
        views = ["V_state"] if split=="compression_retest" else VIEWS
        for iv in ("I0","I1","I2"):
            ay, public = actions.copy(),x.copy()
            if iv=="I0":
                ay[:,0] = 1-ay[:,0]
            elif iv=="I1":
                rows = np.arange(len(x))
                public[rows,idx] = 1-public[rows,idx] if mode=="B3" else public[rows,idx]+.25
            for view in views:
                batch = tag+"/"+iv+"/"+view
                expected_blocks = BLOCKS[view]
                if inventory[batch]["actual_blocks"]!=list(expected_blocks):
                    raise ValueError("undisclosed blocks")
                for arm, observed, ops, name in [("base",x,actions,"base"),("changed",public,ay,iv)]:
                    paths = {k:batch+"/"+arm+"/"+k for k in expected_blocks}
                    checked_inputs.update(paths.values())
                    reg = {k:traces[p] for k,p in paths.items()}
                    state = read(view,decoder,prior,observed,reg,idx,name,mode)
                    generated = roll(mode,state,ops,cand.forward)
                    np.testing.assert_array_equal(generated,fs[batch+"/"+arm])
                    if "state" in reg:
                        native = reg["state"]
                        oracle = model.decode(native)
                        ref = ys[tag+("/base" if name=="base" else "/"+iv)]
                        # Execute the patched native register directly through the output operator.
                        direct = np.empty_like(oracle)
                        for action in (0,1):
                            take = ops[:,0]==action
                            direct[take] = model.forward_registered(native[take],action)
                        selected = direct[:,:1] if mode=="B5" else direct
                        np.testing.assert_array_equal(selected,ref[:,0])
                    count += 1
                examples[f"{mode}/n{size}/{view}"] = inventory[batch]["per_arm_bytes_per_world"]
                view_rows += 1
    if checked_inputs!=set(traces.names):
        raise ValueError("archive contains missing or unexpected recorder inputs")
    return {"native_register_replay":True,"sealed_forecasts_replayed":count,"view_cells":view_rows,
            "unique_trace_references":len(checked_inputs),"per_arm_bytes_per_world":examples,
            "unhooked_retest_policy":"only state per arm; public metadata archived once per world",
            "numeric_precision":"float64; strict array equality against all stored forecast coordinates"}


def pilot_power(out):
    """Resample whole matched pilot worlds to measure power at the fixed sample size."""
    from micro import conditions, key
    ys, fs = Reader(out/"responses.npz"),Reader(out/"forecasts.npz")
    cfg = SPEC["micro"]
    n, reps = cfg["confirm_worlds"],4096
    cutoff = t.isf(TAIL,n-1)/np.sqrt(n)
    result = []
    for i, (_,mode,seed,size) in enumerate(conditions("pilot")):
        tag = key("pilot",mode,seed,size)
        base = ys[tag+"/base"]
        sc = fs[tag+"/scale"]
        target = ys[tag+"/I2"]-base
        rng = np.random.default_rng([813617,i])
        def loss(v):
            prefix = tag+"/I2/"+v
            return world_mse(fs[prefix+"/changed"]-fs[prefix+"/base"],target,sc)
        small, full, public = (loss(v) for v in ("V_state","F","O"))
        if not np.array_equal(small,full):
            raise ValueError("shared state reader should agree pointwise on V_state and F")
        passed = separated = 0
        for _ in range(reps//128):
            idx = rng.integers(0,len(full),(128,n))
            f, o = full[idx],public[idx]
            r, s = np.sqrt(f.mean(1)),np.sqrt(o.mean(1))
            upper = np.sqrt(f.mean(1)+cutoff*f.std(1,ddof=1))
            infl_o = np.divide(o-s[:,None]**2,2*s[:,None],out=np.zeros_like(o),where=s[:,None]>0)
            infl_f = np.divide(f-r[:,None]**2,2*r[:,None],out=np.zeros_like(f),where=r[:,None]>0)
            gain = s-r-cutoff*(infl_o-infl_f).std(1,ddof=1)
            passed += int(np.sum(upper<cfg["gates"]["response_nrmse_upper"]))
            separated += int(np.sum(gain>cfg["gates"]["view_gain_lower"]))
        result.append({"key":tag,"full_adequacy_power":passed/reps,"O_minus_F_gain_power":separated/reps,
                       "V_state_F_equivalence":"pointwise identical projections for all inputs in this simulator",
                       "under_090":min(passed,separated)/reps<.9})
    return {"repetitions":reps,"worlds_per_frozen_checkpoint_size":n,"pilot_count":cfg["pilot_worlds"],
            "unit":"one entirely paired simulated world, conditional on a fixed fit",
            "scope":"Empirical pilot law; all confirmations retain exact threshold pass probability intervals.",
            "all_correct_exact_rate_bound":exact_count(np.ones(n,dtype=bool))["ci"],"cells":result}
