"""P23 fixed-checkpoint assays. Run pilot, then confirm, then rescore."""
import argparse
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

from evidence import Bundle, Reader, ROOT, SPEC, dump, exact_count, file_digest, gain_ci, root_ci, world_mse
from micro_models import fitted, roll, states, teacher

CFG = SPEC["micro"]
SPLITS = SPEC["splits"]
VIEWS = ["S", "O", "V_state", "V_aux", "F"]
BLOCKS = {"S": (), "O": (), "V_state": ("state",), "V_aux": ("norm",),
          "F": ("state", "norm", "features")}


def conditions(stage):
    split_names = ["pilot"] if stage == "pilot" else ["confirmation", "compression_retest"]
    for split in split_names:
        for mode in CFG["fitters"]:
            sizes = CFG["confirmation_sizes_B2"] if mode == "B2" else [0]
            for seed in CFG["seeds_per_fitter"]:
                for size in sizes:
                    yield split, mode, seed, size


def world(split, mode, seed, size):
    n = {"confirmation":CFG["confirm_worlds"], "compression_retest":CFG["retest_worlds"],
         "pilot":CFG["pilot_worlds"]}[split]
    rng = np.random.default_rng([SPLITS[split], int(mode[1]), seed, size])
    x = states(rng, mode, n, size)
    donor = states(rng, mode, n, size)
    j = rng.integers(0, x.shape[1], n)
    a = rng.integers(0, 2, (n, CFG["horizon"]))
    return x, donor, j, a


def fork(x, donor, index, actions, intervention, mode):
    rows = np.arange(len(x))
    y, ay = x.copy(), actions.copy()
    if intervention == "I0":
        ay[:, 0] = 1 - ay[:, 0]
    elif intervention == "I1":
        if mode == "B3":
            y[rows, index] = 1 - x[rows, index]
        else:
            y[rows, index] += .25
    else:
        y[rows, index] = donor[rows, index]
    return y, ay


def read(view, decoder, prior, public, record, idx, intervention, mode):
    if tuple(record) != BLOCKS[view]:
        raise AssertionError("unexpected recorded blocks")
    if "state" in record:
        return record["state"] @ decoder
    initial = public.copy() if view != "S" else np.full_like(public, prior)
    if intervention == "I1" and view == "S":
        rows = np.arange(len(public))
        initial[rows, idx] = (1-prior) if mode=="B3" else prior+.25
    if intervention == "I2":
        rows = np.arange(len(public))
        initial[rows, idx] = prior
        if view == "V_aux" and mode == "B3":
            # In the binary domain, a scalar norm identifies one replaced bit
            # when all unmodified coordinates are known.
            other = (public**2).sum(1) - public[rows, idx]**2
            initial[rows, idx] = np.clip(record["norm"] - other, 0, 1)
    if mode == "B3":
        initial = np.rint(initial)
    return initial


def key(split, mode, seed, size):
    return f"{split}/{mode}/{seed}/n{size}"


def predict(stage, out):
    b, weights, traces = Bundle(), Bundle(), Bundle()
    inventory = {}
    for split, mode, seed, size in conditions(stage):
        tag = key(split, mode, seed, size)
        model, candidate, decoder, scale, prior = fitted(mode, seed, CFG, SPLITS)
        x, donor, j, actions = world(split, mode, seed, size)
        b.add(tag + "/scale", scale)
        for label, val in [("receiver",x),("actions",actions),("coordinate",j)]:
            traces.add(tag+"/"+label,val)
        for label, net in [("net",model),("candidate",candidate)]:
            for name, value in {"features":net.hidden,"bias":net.bias,"chart":net.chart,
                                "out0":net.output[0],"out1":net.output[1]}.items():
                weights.add(f"{mode}/{seed}/{label}/{name}",value)
        weights.add(f"{mode}/{seed}/decoder",decoder)
        for iv in ("I0", "I1", "I2"):
            actual, ay = fork(x, donor, j, actions, iv, mode)
            public = actual if iv == "I1" else x
            patches = model.checkpoint(x)
            if iv=="I1":
                patches = model.checkpoint(actual)
            elif iv=="I2":
                # Exchange the simulator's input register of one matched world/coordinate.
                donor_state = model.checkpoint(donor)
                rows = np.arange(len(x))
                patches[rows,j] = donor_state[rows,j]
            if not np.array_equal(patches,model.checkpoint(actual)):
                raise ValueError("register exchange inconsistent with the announced semantic operation")
            views = ["V_state"] if split == "compression_retest" else VIEWS
            for v in views:
                base_record = model.capture_registered(model.checkpoint(x),BLOCKS[v])
                patched_record = model.capture_registered(patches,BLOCKS[v])
                # Archive exactly the tensors received by the predictor, indexed by world.
                batch = tag+"/"+iv+"/"+v
                inventory[batch] = {"actual_blocks":list(patched_record),"worlds":len(x),"invalid":0,
                    "per_arm_bytes_per_world":sum(a.nbytes for a in patched_record.values())//len(x)}
                for name, record in [("base",base_record),("changed",patched_record)]:
                    for block,value in record.items():
                        traces.add(batch+"/"+name+"/"+block,value)
                ac = read(v, decoder, prior, x, base_record, j, "base", mode)
                at = read(v, decoder, prior, public, patched_record, j, iv, mode)
                a = roll(mode, ac, actions, candidate.forward)
                y = roll(mode, at, ay, candidate.forward)
                for arm, path in [("base",a),("changed",y)]:
                    b.add(f"{tag}/{iv}/{v}/{arm}",path)
    dump(out/"checkpoint_inventory.json",inventory)
    return {"forecasts":b.save(out/"forecasts.npz"),"weights":weights.save(out/"weights.npz"),
            "traces":traces.save(out/"traces.npz"),"inventory":file_digest(out/"checkpoint_inventory.json"),
            "protocol":file_digest(ROOT/"spec.json"),
            "sources":{p:file_digest(ROOT/p) for p in ["micro_models.py","micro.py","evidence.py"]}}


def observe(stage, out):
    b = Bundle()
    inventory = {}
    for split, mode, seed, size in conditions(stage):
        tag = key(split, mode, seed, size)
        x, donor, j, actions = world(split, mode, seed, size)
        model, *_ = fitted(mode, seed, CFG, SPLITS)
        base = roll(mode, x, actions, model.forward)
        baseline = roll(mode, x, actions, lambda s,u: teacher(mode,s,u))
        b.add(tag+"/true",baseline)
        b.add(tag+"/base",base)
        b.add(tag+"/index", j.astype(np.int16))
        if split != "compression_retest":
            full = model.capture(x, BLOCKS["F"])
            small = model.capture(x, BLOCKS["V_state"])
            assert np.array_equal(full["state"],small["state"])
            inventory[tag] = {k:{"shape":list(v.shape),"dtype":str(v.dtype),"bytes":v.nbytes}
                              for k,v in full.items()}
        for iv in ("I0","I1","I2"):
            target, ay = fork(x, donor, j, actions, iv, mode)
            effects = roll(mode, target, ay, model.forward)
            b.add(f"{tag}/{iv}",effects)
        self_state, sham = fork(x, x, j, actions, "I2", mode)
        assert np.array_equal(roll(mode,self_state,sham,model.forward),base)
        wrong, ay = fork(x,np.roll(donor,1,0),j,actions,"I2",mode)
        b.add(tag+"/wrong",roll(mode,wrong,ay,model.forward))
    dump(out/"inventory.json",inventory)
    return b.save(out/"responses.npz")


def score(stage, out):
    receipt = json.loads((out/"seals.json").read_text(encoding="utf-8"))
    before = json.loads((out/"forecast_seal.json").read_text(encoding="utf-8"))
    if before != {k:v for k,v in receipt.items() if k!="responses"}:
        raise ValueError("scoring receipt differs from forecast lock")
    for fn, keyname in [("forecasts.npz","forecasts"),("responses.npz","responses"),("weights.npz","weights"),
                        ("traces.npz","traces"),("checkpoint_inventory.json","inventory")]:
        if file_digest(out/fn) != receipt[keyname]:
            raise ValueError(f"seal mismatch: {fn}")
    f, y = Reader(out/"forecasts.npz"), Reader(out/"responses.npz")
    rows = []
    for split, mode, seed, size in conditions(stage):
        tag = key(split, mode, seed, size)
        scale, base = f[tag+"/scale"], y[tag+"/base"]
        baseline = root_ci(world_mse(base,y[tag+"/true"],scale))
        for iv in ("I0","I1","I2"):
            true = (y[f"{tag}/{iv}"]-base).astype(float)
            views = ["V_state"] if split == "compression_retest" else VIEWS
            losses = {}
            stats = {}
            for v in views:
                changed = f[f"{tag}/{iv}/{v}/changed"]
                initial = f[f"{tag}/{iv}/{v}/base"]
                delta = (changed-initial).astype(float)
                mse = world_mse(delta,true,scale)
                losses[v] = mse
                stats[v] = {"response_nrmse":root_ci(mse),
                            "eight_step_absolute_nrmse":root_ci(world_mse(changed,y[f"{tag}/{iv}"],scale)),
                            "worlds_below_005":exact_count(np.sqrt(mse)<.05),
                            "first_step_nrmse":root_ci(world_mse(delta[:,:1],true[:,:1],scale))}
            wrong = root_ci(world_mse(y[tag+"/wrong"],y[tag+"/I2"],scale))
            row = {"key":tag,"iv":iv,"baseline":baseline,"views":stats,"wrong_donor_nrmse":wrong,
                   "count":len(true),"invalid":0,"sham_max":0.}
            if "F" in views:
                row["gain_vs_full"]={v:gain_ci(losses[v],losses["F"]) for v in views[:-1]}
            rows.append(row)
    return {"intervals":"point, lower, upper (approximate Bonferroni paired-world t). "
         "Exact binomial limits are supplied for threshold exceedance. Numerical zeros only describe observed worlds.",
            "arithmetic":"float64 for actual and predicted trajectories, scales and MSE",
            "primary":"The 8-step normalized response and the paired V_state-F contrast on a fixed toy checkpoint",
            "rows":rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage",choices=["pilot","freeze","confirm","rescore"],required=True)
    args = p.parse_args()
    stage = "pilot" if args.stage == "pilot" else "confirm"
    out = ROOT / ("micro_pilot" if stage == "pilot" else "micro_evidence")
    from micro_audit import freeze, check_lock, audit_traces, pilot_power
    if args.stage == "freeze":
        print(freeze())
        raise SystemExit(0)
    if args.stage in ("confirm","rescore"):
        check_lock()
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=="confirm" and (out/"seals.json").exists():
        raise SystemExit("Confirmation already sealed. Use --stage rescore.")
    if args.stage != "rescore":
        seals = predict(stage,out)
        dump(out/"forecast_seal.json",seals)
        seals["responses"] = observe(stage,out)
        dump(out/"seals.json",seals)
    result = score(stage,out)
    if args.stage=="rescore":
        if result != json.loads((out/"results.json").read_text(encoding="utf-8")):
            raise ValueError("archived results differ from independently rescored predictions")
        print(audit_traces(stage,out))
    else:
        dump(out/"results.json",result)
        dump(out/"replay.json",audit_traces(stage,out))
        if stage=="pilot":
            dump(out/"power.json",pilot_power(out))
    print(out/"results.json")
