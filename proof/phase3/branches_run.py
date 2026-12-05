"""Run the P20–P22 paired forecasts, private interventions and independent rescoring."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

import branches_candidates as candidates
import branches_worlds as worlds
from branches_score import score


HERE = Path(__file__).resolve().parent
SPEC = HERE / "branches_spec.json"
CASES = [("B1",2),("B2",4),("B2",8),("B2",12),("B2",16),("B3",5),("B4",1),("B5",2)]
CONFIRM_CASES = CASES + [("B2",20)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda v: v.item())+"\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def phase2_summary():
    base = HERE.parent
    diagnostic = []
    for p in sorted((base / "branches").glob("B*/metrics.json")):
        family = p.parent.name[:2]
        upgraded = base / "calibration_v2" / family / "metrics.json"
        record = read(upgraded if upgraded.exists() else p)
        diagnostic.append([record[f"d{i}"] for i in range(1,7)])
    prior = read(base / "equations/mismatch_metrics.json")
    matrix = prior["matrix"]["nrmse_matrix"]
    verdicts = {case: sorted({d["verdict"] for d in v["decisions"].values()})
                for case,v in prior["challenges"]["seeds"]["42"].items()
                if isinstance(v,dict) and "decisions" in v}
    return {"diagnostics":diagnostic,"matrix":list(matrix.values()),"verdicts":verdicts}


def fitted_readers(spec):
    sizes = {"B1":[2],"B2":[4,8],"B3":[5],"B4":[1],"B5":[2]}
    models, calibration = {}, {}
    for i,(family,ds) in enumerate(sizes.items()):
        trains = [worlds.public_training(family,d,worlds.seeded(spec["seeds"]["training"],i,d),
                                         spec["split"]["training_worlds"]) for d in ds]
        model = candidates.fit(family,trains)
        cal = worlds.public_training(family,ds[0],worlds.seeded(spec["seeds"]["calibration"],i),
                                     spec["split"]["calibration_worlds"])
        q = {"x":cal["x"][:,None],"ops":cal["ops"][:,None,None],
             "boundary":cal["boundary"]}
        pred = candidates.predict(family,model,q)[:,0,0]
        label = cal["y"][:,:pred.shape[1]]
        calibration[family] = {"one_step_nrmse":float(np.sqrt(np.mean(((pred-label)/model["scale"])**2))),
                               "train_worlds_by_size":{str(d):len(t["x"]) for d,t in zip(ds,trains)}}
        models[family] = model
    model = models["B4"]
    rng = worlds.seeded(spec["seeds"]["calibration"],99)
    lo, hi = -0.25,0.25
    history = []
    for _ in range(spec["design"]["guard_calibration_queries"]):
        mid = (lo+hi)/2
        y = worlds.guard_observation(mid,rng)
        side = candidates.choose_guard_half(model,mid,y)
        history.append([mid,y,side])
        if side:
            hi = mid
        else:
            lo = mid
    model["theta"] = (lo+hi)/2
    calibration["B4"]["guard_bracket"] = [lo,hi]
    calibration["B4"]["diagnostic_queries"] = history
    calibration["B3"]["observed_training_edges"] = models["B3"]["edges"]
    calibration["B2"]["fitted_shared_kernels"] = models["B2"]["coeff"].tolist()
    calibration["B5"]["fitted_history_coefficients"] = models["B5"]["history"].tolist()
    return models, calibration


def public_file(directory, index, family, size, request, model, summary):
    # S worker has no access to the world-specific initial state.
    reduced = {k:v for k,v in request.items() if k!="x"}
    pred = candidates.predict(family,model,request)
    values = dict(request, public=pred.astype("f"), scale=model["scale"],
                  summary=candidates.predict(family,model,reduced,summary=summary).astype("f"))
    alt = {"B1":"wrong_basis","B2":"wrong_labels","B5":"order_one"}.get(family)
    if alt:
        values["alternative"] = candidates.predict(family,model,request,alternative=alt).astype("f")
    if family == "B2":
        values["scan"] = candidates.calibrate_field_scan(model,size)
        if size in model["dense"]:
            values["dense"] = candidates.predict(family,model,request,alternative="dense").astype("f")
    if family == "B5":
        wrong = dict(request,x=request["x"][:,:,::-1])
        values["wrong_time"] = candidates.predict(family,model,wrong).astype("f")
    name = f"{index}_{family}_{size}_forecast.npz"
    np.savez_compressed(directory/name,**values)
    return name


def fixed_controls(family, size, r, rng, n):
    out = {}
    if family == "B2":
        out["field_scan"] = worlds.field_scan(size,r,rng).astype("f")
    elif family == "B3":
        # Independently enumerate all trigger tuples from matched public resets in every world.
        cube = np.array(list(product((0.,1.), repeat=3)))
        full = np.broadcast_to(r["x"][:,0:1],(n,8,size)).copy()
        full[:,:,:3] = cube
        y = worlds.transition("B3",full.reshape(-1,size),np.zeros(n*8,int),np.zeros(n*8,int))
        observed = y.reshape(n,8,size)[:,:,3]
        out["cube_covered"] = np.all(observed == cube.sum(axis=1)%2,axis=1)
        # Identity and conditional flip agree on trigger=0. A missing (1,1,1) table
        # cell admits two different bounded-arity continuations.
        flip = (cube[:,0]+cube[:,1])%2
        out["inactive_trigger_collision"] = np.array_equal(flip[cube[:,0]==0],cube[cube[:,0]==0,1])
        other = observed[0].copy()
        other[-1] = 1-other[-1]
        out["missing_cell_collision"] = np.array_equal(other[:-1],observed[0,:-1]) and other[-1]!=observed[0,-1]
        dense = (1-np.prod(1-2*cube,axis=1))/2
        out["dense_truth_table_max_error"] = np.max(abs(observed-dense))
    elif family == "B4":
        xs = r["x"][:,:,0]
        theta = 0.037
        # Each probe has an independent sensor draw with the same deterministic bound.
        def observe(y):
            return y+rng.uniform(-0.0001,0.0001,y.shape)
        widths = xs[:,1::2]-xs[:,::2]
        slopes = 0.32*xs-0.55
        right = 0.48*xs+0.55
        blend = 1/(1+np.exp(-400*(xs-theta)))
        smooth = observe(slopes*(1-blend)+right*blend)
        out["smooth_gap"] = abs(smooth[:,1::2]-smooth[:,::2])
        for name,y in [("equal_arm_margin",slopes),("bounded_margin",0.5*xs+0.1)]:
            z = observe(y)
            out[name] = abs(z[:,-1]-z[:,-2])-0.5*widths[:,-1]-0.0002
        h = 0.03
        x = np.broadcast_to(np.array([-h,0,h]),(n,3))
        for name,signal in [("kink_margin",np.where(x<0,0.12*x,0.48*x)),("smooth_kink_margin",x**2)]:
            z = observe(signal)
            out[name] = abs(z[:,0]-2*z[:,1]+z[:,2])/h-2*h*2-4*0.0001/h
        out["coverage"] = (xs[:,-2]<theta)&(xs[:,-1]>=theta)
        hidden = np.linspace(-1,-0.01,63)
        out["single_side_collision"] = np.all(np.where(hidden<0.05,0.32*hidden-0.55,0.48*hidden+0.55)
                                              ==np.where(hidden<0.6,0.32*hidden-0.55,0.48*hidden+0.55))
    elif family == "B5":
        clean = worlds.execute(family,r,rng,sensor=False)
        out["companion_clean_max"] = np.max(abs(clean-worlds.companion(r)),axis=(1,2,3))
        now = r["x"][:,:,0]
        null = 0.8*now+rng.uniform(-0.0001,0.0001,now.shape)
        out["zero_slope"] = (null[:,1]-null[:,0])/(2*r["dose"])
        # A hidden initial offset can fork futures even when both observed histories match.
        e = rng.uniform(0.2,0.4,n)
        now = r["x"][:,0,0]
        out["hidden_fork"] = (0.8*now+e)-(0.8*now-e)
    return out


def rescore(directory):
    prereg = read(directory/"forecast_lock.json")
    if prereg["spec_sha256"] != digest(SPEC):
        raise ValueError("branch protocol digest mismatch")
    answer_lock = read(directory/"answer_lock.json")
    if answer_lock["forecast_lock_sha256"] != digest(directory/"forecast_lock.json"):
        raise ValueError("forecasts no longer match scoring lock")
    output = {"protocol_sha256":prereg["spec_sha256"],"items":{}}
    cases = CASES if prereg["split"]=="pilot" else CONFIRM_CASES
    for i,(family,size) in enumerate(cases):
        key = f"{i}_{family}_{size}"
        pred, ans = directory/(key+"_forecast.npz"), directory/(key+"_answers.npz")
        if digest(pred)!=prereg["files"][pred.name] or digest(ans)!=answer_lock["files"][ans.name]:
            raise ValueError("archive digest mismatch: "+key)
        with np.load(pred,allow_pickle=False) as f, np.load(ans,allow_pickle=False) as a:
            result = score(family,size,f,a)
            result["details"]["i2_replay_max_abs"] = float(a["i2_replay_max_abs"])
            result["details"].update({k:a[k].item() for k in a.files if "collision" in k or k=="dense_truth_table_max_error"})
            result["worlds_scheduled"] = result["worlds_scored"] = f["x"].shape[0]
            result["i0_public"] = size in (4,8) if family=="B2" else family!="B4"
            result["i1_public"] = True
            result["i2"] = "matched semantic donor replay"
            result["VF"] = "the stored O predictor is admissible after adding any trace blocks; no empirical gain is inferred"
            output["items"][key] = result
    return output


def run(mode):
    spec = read(SPEC)
    n = spec["split"]["pilot_worlds" if mode=="pilot" else "confirm_worlds"]
    seed = spec["seeds"]["pilot" if mode=="pilot" else "confirmation"]
    directory = HERE/"branch_results"/mode
    directory.mkdir(exist_ok=True,parents=True)
    models, calibration = fitted_readers(spec)
    write(directory/"calibration.json",calibration)
    summary = phase2_summary()
    write(directory/"summary_input.json",summary)
    files = {}
    cases = CASES if mode=="pilot" else CONFIRM_CASES
    for i,(family,size) in enumerate(cases):
        r = worlds.make_request(family,size,n,worlds.seeded(seed,i),calibration["B4"]["guard_bracket"])
        name = public_file(directory,i,family,size,r,models[family],summary)
        files[name] = digest(directory/name)
    lock = {"spec_sha256":digest(SPEC),"summary_input_sha256":digest(directory/"summary_input.json"),
            "calibration_sha256":digest(directory/"calibration.json"),"candidate_sha256":digest(Path(candidates.__file__)),
            "files":files,"split":mode,"stage":"sealed public forecasts before future execution"}
    write(directory/"forecast_lock.json",lock)
    answers = {}
    for i,(family,size) in enumerate(cases):
        key = f"{i}_{family}_{size}"
        with np.load(directory/(key+"_forecast.npz"),allow_pickle=False) as f:
            r = {k:f[k] for k in ("x","offsets","ops","pos","dose","boundary")}
        truth = worlds.execute(family,r,worlds.seeded(seed,i,1))
        replay = worlds.execute(family,r,worlds.seeded(seed,i,1),donor=True)
        extra = fixed_controls(family,size,r,worlds.seeded(seed,i,2),n)
        name = key+"_answers.npz"
        np.savez_compressed(directory/name,truth=truth.astype("f"),i2_replay_max_abs=np.max(abs(truth-replay)),**extra)
        answers[name] = digest(directory/name)
    write(directory/"answer_lock.json",{"forecast_lock_sha256":digest(directory/"forecast_lock.json"),"files":answers})
    result = rescore(directory)
    write(directory/"results.json",result)
    print(f"{mode}: {len(result['items'])} cases; {n} independent world resets per case")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--confirm", action="store_true")
    group.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    if args.rescore:
        directory = HERE/"branch_results"/"confirmation"
        if rescore(directory)!=read(directory/"results.json"):
            raise SystemExit("rescored metrics disagree with recorded result")
        print("All sealed branch forecasts/answers verified; offline scores match.")
    else:
        run("pilot" if args.pilot else "confirmation")
