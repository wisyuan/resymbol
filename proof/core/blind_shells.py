"""Paired raw, online and offline-aligned observations on the frozen P16 shell challenges."""

import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmark_views import supervised_view
from blind_acceptance import count_rate, score_verdict
from blind_evaluator import (SealedPrediction, Witness, all_pair_intervals, decide, fit_and_predict, paired_gap,
                             save_predictions, score_predictions, training_scale)
from inverse_id_schema import array_hash
from protocol_fixtures import Probe, binary_table_check, exclusion_witnesses, history_collision


ROOT = Path(__file__).resolve().parents[1]


def load_adapter(name):
    path = ROOT / "interface" / name / "frontend.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ORDER = load_adapter("stuttering_and_order")
FACTORS = load_adapter("factorized_readout")
SHELLS = ("normal","reverse","stutter","sparse","additive","composed","unplanned","occluded","interacting")
INFORMATIVE = SHELLS[:6]


def fit_sensors(rng, calibration_rng, d, n):
    """Readout calibration pulses are public laboratory interventions on independent training states."""
    x = rng.uniform(-2,2,(n,d))
    result = {}
    for key, width in (("time",d),("time_and_position",d+2)):
        pulses = rng.uniform(-2,2,(n,width))
        result[key] = ORDER.fit_frontend(ORDER.calibration_pairs(pulses, noise=.0001,rng=rng))
    for k, (mix,gate,inter) in {"sparse":(False,True,0.),"additive":(True,False,0.),
                               "composed":(True,True,0.),"occluded":(True,True,0.),
                               "interacting":(True,True,1.)}.items():
        data = FACTORS.calibration_data(x,mixing=mix,gate=gate,interaction=inter,noise=0.,
                                        rng=rng,calibration_rng=calibration_rng)
        result[k] = FACTORS.fit_frontend(data)
    return result


def adapter_storage(value):
    """Count resident numeric values (including diagnostic contrasts) at their array dtypes."""
    if isinstance(value,dict):
        parts = [adapter_storage(v) for v in value.values()]
        return tuple(map(sum,zip(*parts))) if parts else (0,0)
    if isinstance(value,str) or value is None:
        return 0,0
    arr = np.asarray(value)
    return int(arr.size),int(arr.nbytes)


def visible_replay(module, model, public):
    """Every call receives only the physical prefix that has arrived by that cut."""
    events = []
    final = None
    for t in range(1,len(public["obs"])+1):
        final = module.transform_prefix(model,{k:v[:t] for k,v in public.items()})
        for e in final["events"]:
            if e["published_at"] == t-1:
                events.append(e)
    if events != final["events"]:
        raise AssertionError("a previously published event was retracted")
    return final


def acquire(x, shell, sensors, rng):
    """Only x (one or two already-released states) can enter an encoding.

    Oracle rows are taken directly from x in a separate offline-only process.
    Raw truncation takes the last two actual exposures on the registered sensor
    coordinates; invalid measurements receive a fixed zero value.
    """
    d = x.shape[1]
    accepted = None
    if shell in ("normal","reverse","stutter","unplanned"):
        mode = "reverse" if shell in ("reverse","unplanned") else shell
        repetitions = rng.integers(2,5,len(x)) if shell == "stutter" else 1
        raw, _ = ORDER.encode_shell(x,mode=mode,repeats=repetitions,planning=shell!="unplanned")
        accepted = visible_replay(ORDER,sensors["time"],raw)
    else:
        mix, gate = shell != "sparse", shell != "additive"
        physical, _ = FACTORS.encode_shell(x,mixing=mix,gate=gate,occluded=shell=="occluded",
                                            interaction=float(shell=="interacting"))
        raw = physical
        if shell == "composed":
            # A position and the sensor-valid bit are live physical port signals.
            # The outer recorder receives these alongside the measured analog samples.
            payload = np.column_stack((physical["obs"],physical["queries"],physical["mask"]))
            raw, _ = ORDER.encode_shell(payload,mode="reverse",repeats=rng.integers(1,4,len(payload)))
            outer = visible_replay(ORDER,sensors["time_and_position"],raw)
            if outer["status"] != "ok":
                raise AssertionError("outer recording lost the public sensor clock")
            restored = np.array([e["value"] for e in outer["events"]])
            physical = {"obs":restored[:,:d],"queries":restored[:,d:d+1],"mask":restored[:,d+1:],
                        "times":np.arange(len(restored))[:,None],"ops":np.zeros((len(restored),1))}
        accepted = visible_replay(FACTORS,sensors[shell],physical)
    sensed = np.where(raw["mask"],raw["obs"][:,:d],0.)[-len(x):]
    good = accepted["status"] == "ok" and len(accepted["events"]) == len(x)
    if good:
        aligned = np.array([e["value"] for e in accepted["events"]])
    else:
        aligned = np.zeros_like(x)
    return sensed, aligned, good


def source_transition(challenge, past, current):
    """Private simulator used for both the ordinary trajectory and the reset experiment."""
    if challenge == "parity":
        new = current.copy()
        new[:,3] = current[:,:3].sum(axis=1)%2
        return new
    if challenge == "history":
        return .8*current-.15*past
    raise ValueError("unknown physical source")


def histories(challenge, rng, n, h, *, training):
    """Return public warm-up and an evaluator-only continuation, retaining whole factorial worlds."""
    t = h+2
    if challenge == "parity":
        if training:
            initial = rng.integers(2,size=(n,8)).astype(float)
            trajectory = np.repeat(initial[:,None,:],t,axis=1)
            trajectory[:,1:] = source_transition(challenge,initial,initial)[:,None,:]
            return trajectory, np.arange(n)
        old = np.repeat(rng.uniform(-1,1,size=(n,8)),8,axis=0)
        current = np.zeros_like(old)
        current[:,:3] = np.tile(list(itertools.product((0,1), repeat=3)),(n,1))
        trajectory = np.repeat(current[:,None,:],t,axis=1)
        trajectory[:,0] = old
        trajectory[:,2:] = source_transition(challenge,old,current)[:,None,:]
        return trajectory,np.repeat(np.arange(n),8)
    if challenge != "history":
        raise ValueError("unknown shell challenge")
    if training:
        pair = rng.uniform(-2,2,size=(n,2,8))
        groups = np.arange(n)
    else:
        # Same current sensor in the two arms; the older value differs in sign.
        # Each coordinate follows the registered scalar recurrence independently.
        current = rng.uniform(-.6,.6,size=(n,8))
        older = rng.uniform(.8,2,size=(n,8))
        pair = np.stack((np.stack((older,current),axis=1),np.stack((-older,current),axis=1)),axis=1)
        pair = pair.reshape(2*n,2,8)
        groups = np.repeat(np.arange(n),2)
    trajectory = np.empty((len(pair),t,8))
    trajectory[:,:2] = pair
    for i in range(2,t):
        trajectory[:,i] = source_transition(challenge,trajectory[:,i-2],trajectory[:,i-1])
    return trajectory, groups


def public_reset_probes(challenge, rng, d=8):
    """Evaluator supplies matched public reset pulses and measured responses.

    Both generators receive the identical binary reset design, including the
    zero arm, all 16 one-coordinate pulses, and independent mixed reset arms.
    These calibration interventions are noiseless under the frozen probe design.
    """
    controls = np.vstack((np.zeros((1,2*d)),np.eye(2*d),rng.integers(2,size=(48,2*d))))
    past, current = controls[:, :d], controls[:, d:]
    return Probe(past,current,np.zeros(len(past)),source_transition(challenge,past,current))


def make_request(prefix, h, observed=None):
    """The public acquisition schedule is open-loop; no future observation is needed."""
    b,p,d = prefix.shape
    length = p+h
    mask = np.ones((b,length,1),dtype=bool)
    if observed is not None:
        mask[:,:p,0] = np.asarray(observed,dtype=bool)[:,None]
    return {"obs":prefix, "times":np.broadcast_to(np.arange(length)[None,:,None],(b,length,1)),
            "ops":np.zeros((b,length,1),dtype=int), "mask":mask,
            "queries":np.broadcast_to(np.arange(d)[None,None,:],(b,length,d))}


def subset_score(values, y, scale):
    sealed = SealedPrediction(values,{},array_hash(values))
    return score_predictions(sealed,y,np.ones_like(y,dtype=bool),scale)


def seal_group(challenge, candidates, directory, train, warm, sensors, rng, h):
    """Independent workers for the blind and oracle representations. No response input."""
    views = {"raw":[], "online":[], "oracle":[]}
    coverage = {}
    for shell in SHELLS:
        captured = [acquire(x,shell,sensors,rng) for x in warm]
        coverage[shell] = np.array([c[2] for c in captured])
        views["raw"].append(np.stack([c[0] for c in captured]))
        views["online"].append(np.stack([c[1] for c in captured]))
        views["oracle"].append(warm)
    predictions, refs = {}, {}
    for baseline, blocks in views.items():
        # All oracle shell rows are the identical clean prefix. Predict once
        # per world and index it into the offline upper comparison for each shell.
        prefix = blocks[0] if baseline == "oracle" else np.concatenate(blocks)
        good = None
        if baseline == "online":
            good = np.concatenate([coverage[s] for s in SHELLS])
        elif baseline == "raw":
            good = np.concatenate([np.full(len(warm),s != "occluded") for s in SHELLS])
        request = make_request(prefix,h,good)
        predictions[baseline], refs[baseline] = {}, {}
        for name, path in candidates.items():
            started = time.perf_counter()
            seal = fit_and_predict(path,train,request)
            destination = directory/f"{challenge}-{baseline}-{name}.npz"
            save_predictions(destination,seal)
            refs[baseline][name] = {"file":destination.relative_to(directory.parent.parent).as_posix(),
                                    "sha256":seal.digest,"fit_predict_seconds":time.perf_counter()-started}
            pred = seal.values
            predictions[baseline][name] = ([pred]*len(SHELLS) if baseline == "oracle"
                                            else np.split(pred,len(SHELLS)))
    return predictions, refs, {k:np.stack(v) for k,v in views.items()}, coverage


def measured_companion(probe, warm, response, bound):
    """A pair of compatible representations, conditional on the public reset domain.

    Determine the two scalar weights independently from two basis pulses.
    Test every other coordinate pulse, inactive channel, independent mixed
    reset and held-out paired response. The realization identity then applies
    at every horizon to the two exhibited parameterizations.
    """
    old, current, y = probe.older,probe.current,probe.response
    d = y.shape[-1]
    if len(y) <= 2*d+1 or not np.all(probe.action == probe.action[0]):
        return None
    if not np.array_equal(np.column_stack((old,current))[:2*d+1],np.vstack((np.zeros((1,2*d)),np.eye(2*d)))):
        return None
    a, b = float(y[d+1,0]-y[0,0]),float(y[1,0]-y[0,0])
    def check():
        if abs(b) <= 4*bound or np.max(abs(y-a*current-b*old)) > bound:
            return False
        future = response[:,None,:] if response.ndim == 2 else response
        past, state = warm[:,0],warm[:,1]
        for t in range(future.shape[1]):
            past,state = state,a*state+b*past
            if np.max(abs(future[:,t]-state)) > bound:
                return False
        direct = np.hstack((a*np.eye(d),b*np.eye(d)))
        companion = np.kron(np.array([[a,b],[1.,0.]]),np.eye(d))
        projection = np.hstack((np.eye(d),np.zeros((d,d))))
        return (np.array_equal(projection @ companion,direct)
                and np.array_equal(companion[d:],projection))
    if not check():
        return None
    return Witness("state_transform","same noiseless controlled resets and bounded paired output measurement on each coordinate",
                   f"Public impulse responses give current coefficient {a:.12g}, older coefficient {b:.12g}. "
                   "All coordinate pulses, independent mixed resets and every measured held-out horizon agree. "
                   "The exhibited direct recurrence and companion realization intertwine for every initial pair.",check)


def score_group(config, pred, refs, views, coverage, warm, y, ids, scale, sensors, probe_rng, reset_probes):
    settings = config["statistics"]
    bound = config["noise"]["low_uniform_halfwidth"]
    kwargs = dict(confidence=settings["confidence"],resamples=settings["bootstrap_replicates"],
                  seed=settings["bootstrap_seed"])
    result, worlds = {}, np.unique(ids)
    observed = {key:[] for key in ("matched_response", "matched_raw_readout", "matched_response_valid",
                                   "pulse_response", "pulse_raw_readout", "pulse_valid")}
    for k,shell in enumerate(SHELLS):
        scores = {base:{name:subset_score(blocks[k],y,scale) for name,blocks in cells.items()}
                  for base,cells in pred.items()}
        gaps = all_pair_intervals(scores["online"],ids,**kwargs)["adjusted"]
        loss, evidence = {}, []
        for name in pred["online"]:
            a,b = (scores[key][name] for key in ("oracle","online"))
            loss[name] = {"point":b["nrmse"]-a["nrmse"],
                          "paired_ci95":paired_gap(a["trajectory_mse"],b["trajectory_mse"],ids,**kwargs)}
        # These are measured intervention responses, already downstream of
        # sealing every candidate. Only the evaluator opens the continuations.
        measured = [acquire(response[None,:],shell,sensors,probe_rng) for response in y[:,0]]
        pulse_response = [acquire(row[None,:],shell,sensors,probe_rng) for row in reset_probes.response]
        observed["matched_response"].append(np.stack([e[1][0] for e in measured]))
        observed["matched_raw_readout"].append(np.stack([e[0][0] for e in measured]))
        observed["matched_response_valid"].append([e[2] for e in measured])
        observed["pulse_response"].append(np.stack([e[1][0] for e in pulse_response]))
        observed["pulse_raw_readout"].append(np.stack([e[0][0] for e in pulse_response]))
        observed["pulse_valid"].append([e[2] for e in pulse_response])
        observed_pulses = (Probe(reset_probes.older,reset_probes.current,reset_probes.action,
                               observed["pulse_response"][-1])
                           if all(p[2] for p in pulse_response) else None)
        for world in worlds:
            rows = np.flatnonzero(ids == world)
            full = bool(coverage[shell][rows].all() and all(measured[i][2] for i in rows))
            point = {name:float(np.sqrt(np.mean(np.asarray(v["trajectory_mse"])[rows])))
                     for name,v in scores["online"].items()}
            response = observed["matched_response"][-1][rows]
            local = views["online"][k,rows]
            # The resets were executed at exactly the public commanded settings.
            # Sensor coordinates used as the candidate interface must reproduce
            # those settings before a structural certificate can be attached.
            reset_error = float(np.max(abs(local-warm[rows])))
            diagnostics = {"world":int(world),"covered":full,"reset_roundtrip_error":reset_error}
            certs, equality = {}, {}
            if full and reset_error < 1e-8:
                probe = Probe(warm[rows,0],warm[rows,1],np.zeros(len(rows)),response)
                if binary_table_check(probe,bound+1e-8):
                    certs = exclusion_witnesses(probe,bound+1e-8)
                if observed_pulses and not ({"B1","B5"} & set(certs)):
                    # These are the actual scored public query observations.
                    # Reacquire the intervention through the shell at step one.
                    public_future = y[rows].copy()
                    public_future[:,0] = response
                    witness = measured_companion(observed_pulses,local,public_future,bound+1e-8)
                    if witness is not None:
                        equality[("B1","B5")] = witness
            verdict = decide(point,gaps,delta=settings["separation"],epsilon=settings["equivalence"],
                             absolute_limit=settings["absolute_nrmse"],exclusions=certs,equivalence=equality)
            diagnostics.update(verdict)
            collision = history_collision(local[:,-1],np.zeros(len(rows)),response,bound+1e-8)
            resolved = history_collision(local,np.zeros(len(rows)),response,bound+1e-8)
            diagnostics["collision_lower_bound"] = collision["worst_absolute_error_lower_bound"]
            diagnostics["rich_prefix_resolves"] = bool(full and diagnostics["collision_lower_bound"] > .05 and
                resolved["response_diameter"] == 0 and point["B5"] < settings["absolute_nrmse"])
            evidence.append(diagnostics)
        result[shell] = {"NRMSE":{b:{n:s["nrmse"] for n,s in row.items()} for b,row in scores.items()},
                         "step_rmse":{b:{n:s["step_rmse"] for n,s in row.items()} for b,row in scores.items()},
                         "online_minus_oracle":loss,"online_adjusted_pair_gap":{
                             f"{a}/{b}":list(interval) for (a,b),interval in gaps.items()},
                         "world_decisions":evidence, "all_public_prefixes_recovered":bool(coverage[shell].all()),
                         "trajectories":len(ids),"independent_worlds":len(worlds)}
    shell_rows = np.arange(len(SHELLS)*len(ids)).reshape(len(SHELLS),len(ids))
    evidence = {"targets":y, "scale":scale, "mask":np.ones_like(y,dtype=bool), "world_ids":ids,
                "shell_names":np.asarray(SHELLS), "raw_prediction_indices":shell_rows,
                "online_prediction_indices":shell_rows,
                "oracle_prediction_indices":np.broadcast_to(np.arange(len(ids)),shell_rows.shape),
                "reset_prefix":warm, "matched_action":np.zeros(len(ids),dtype=int),
                "online_prefix":views["online"], "raw_prefix":views["raw"],
                "prefix_valid":np.stack([coverage[s] for s in SHELLS]), "pulse_older":reset_probes.older,
                "pulse_current":reset_probes.current, "pulse_action":reset_probes.action,
                **{key:np.stack(value) for key,value in observed.items()}}
    return {"shells":result, "sealed_prediction_references":refs}, evidence


def accept_report(report, config):
    """Only this final stage receives expected world and shell classes."""
    levels = config["acceptance"]
    for groups in report.values():
        for challenge, group in groups.items():
            for shell, row in group["shells"].items():
                sampled = row["world_decisions"]
                informative = shell in INFORMATIVE
                expected = ("parity" if challenge == "parity" else "twins") if informative else "occluded"
                outcomes = [r["covered"] == informative and score_verdict(expected,r) for r in sampled]
                allowed = {"B3"} if challenge=="parity" else {"B1","B5"}
                errors = sum(bool(allowed & set(r["excluded"])) for r in sampled)
                rate = count_rate(outcomes)
                hist = (count_rate([r["rich_prefix_resolves"] for r in sampled])
                        if informative and challenge=="history" else None)
                minimum = (levels["min_positive_identification_rate"] if informative
                           else levels["min_inconclusive_rate_insufficient"])
                if (rate["rate"] < minimum or errors or
                        (hist and hist["rate"] < levels["min_true_history_collision_recall"])):
                    raise AssertionError(f"{challenge}/{shell}: insufficient evidence {rate}; first={sampled[0]}")
                if informative and max(m["point"] for m in row["online_minus_oracle"].values()) > config[
                        "challenges"]["shells"]["max_excess_nrmse_informative"]:
                    raise AssertionError(f"{challenge}/{shell}: excessive online/oracle discrepancy")
                row.update(decision_rate=rate,false_structural_exclusions=errors,history_collision_recall=hist)


def _run(config,candidates,run_dir,*,development):
    if set(candidates) != {f"B{i}" for i in range(1,6)}:
        raise ValueError("all five frozen candidate paths are required")
    root = Path(run_dir)
    root.mkdir(exist_ok=True,parents=True)
    directory = root / ("shell-dev" if development else "shell-predictions")
    directory.mkdir(exist_ok=False)
    seeds = [314159] if development else config["seeds"]
    n = 8 if development else config["splits"]["test"]
    ntrain = 96 if development else config["splits"]["train"]
    h = config["public_view"]["horizon"]
    if not development and n < config["acceptance"]["min_worlds_per_test_seed"]:
        raise ValueError("insufficient independent test worlds")
    sealed = []
    sensor_costs = {}
    for seed in seeds:
        output = directory / str(seed)
        output.mkdir()
        # Domain-separated children: mixed worlds/arms remain in one test group.
        streams = [np.random.default_rng(v) for v in np.random.SeedSequence(
            [seed,94117,int(development)]).spawn(10)]
        sensors = fit_sensors(streams[0],streams[1],8,ntrain)
        sensor_costs[str(seed)] = {key:dict(zip(("numeric_scalars","numeric_bytes"),adapter_storage(sensor)))
                                   for key,sensor in sensors.items()}
        for j, challenge in enumerate(("parity","history")):
            train_path,_ = histories(challenge,streams[2+2*j],ntrain,h,training=True)
            ids_path,ids = histories(challenge,streams[3+2*j],n,h,training=False)
            # The two public reset states are shared by all shells and controls.
            # Future sensor noise is added only in the post-sealing scoring pass.
            warm = ids_path[:,:2].copy()
            noisy_train = train_path + streams[2+2*j].uniform(-config["noise"]["low_uniform_halfwidth"],
                config["noise"]["low_uniform_halfwidth"],train_path.shape)
            train = supervised_view(noisy_train,np.zeros((len(train_path),h+1),dtype=int))
            pred,refs,views,cov = seal_group(challenge,candidates,output,train,warm,sensors,streams[6],h)
            fixed = dict.fromkeys(range(8),1.) if challenge=="parity" else None
            scale = training_scale(train["targets"],train["mask"],fixed_ranges=fixed)
            probes = public_reset_probes(challenge,streams[9])
            sealed.append((seed,challenge,pred,refs,views,cov,warm,ids_path,ids,scale,sensors,streams[7],streams[8],probes))
    checkpoint = config.get("_checkpoint", lambda phase: None)
    checkpoint("predictions")
    report = {}
    for seed,challenge,pred,refs,views,cov,warm,path,ids,scale,sensors,noise_rng,probe_rng,probes in sealed:
        y = path[:,2:].copy()
        bound = config["noise"]["low_uniform_halfwidth"]
        y += noise_rng.uniform(-bound,bound,y.shape)
        group, evidence = score_group(config,pred,refs,views,cov,warm,y,ids,scale,sensors,probe_rng,probes)
        destination = directory/str(seed)/f"{challenge}-scoring.npz"
        with destination.open("xb") as stream:
            np.savez_compressed(stream,**evidence)
        group["scoring_ref"] = destination.relative_to(root).as_posix()
        group["prediction_index_keys"] = {b:f"{b}_prediction_indices" for b in refs}
        group["index_contract"] = ("For shell k in shell_names, index prediction[indices[k]] on axis zero. "
            "Targets, mask, scale and world_ids are shared. World decisions are ordered by unique sorted world_ids.")
        report.setdefault(str(seed),{})[challenge] = group
    with (directory/"sealed_decisions.json").open("x",encoding="utf-8") as stream:
        json.dump(report,stream,allow_nan=False,separators=(",",":"))
    checkpoint("decisions")
    accept_report(report, config)
    return {"passed":True,"development":development,"seeds":report,"shells":list(SHELLS),
            "warmup":2,"horizon":h,"independent_test_worlds_per_seed":n,
            "independent_train_worlds_per_seed":ntrain,"sensor_calibration_worlds":64,
            "outputs":"eight public query coordinates, equal trajectory weight; all raw and online predictions frozen before targets",
            "origin":"paired factorial reset and paired older-state mechanisms; all shell replays keep the same world ID",
            "fits":"within a mechanism all three baselines fit the same public ordinary development trajectories; only the acquisition varies. "
                   "Each baseline and candidate runs in a fresh restricted process, with all test shells in one predict batch; offline oracle isolated.",
            "unknown_point_forecast":"A missing or nonsupported readout gets a predeclared zero placeholder; five numerical outputs "
                                     "are scored and recorded but cannot attach a structural certificate.",
            "adapter_budget":{"P8":"one learned repeated-exposure threshold per sensor width",
                              "P9":"four 8x8 forward and inverse matrices plus four offsets per acquisition design, "
                                   "alongside four-cell intervention calibration",
                              "P9_forward_inverse_offset_scalars_per_design":4*(8*8*2+8),
                              "per_seed_adapter_storage":sensor_costs,
                              "candidate_fit_predict_pairs":len(seeds)*2*3*5},
            "sources":["interface/stuttering_and_order/frontend.py","interface/factorized_readout/frontend.py"]}


def run_shells(config,candidates,run_dir):
    return _run(config,candidates,run_dir,development=False)


def certificate_mutations():
    rng = np.random.default_rng(713)
    p = public_reset_probes("history",rng)
    warm = np.stack((p.older[-6:],p.current[-6:]),axis=1)
    y = p.response[-6:].copy()
    witness = measured_companion(p,warm,y,1e-8)
    if not witness or not witness.check():
        raise AssertionError("compatible public calibration failed")
    y[0,0] += .4
    if witness.check() or measured_companion(p,warm,y,1e-8):
        raise AssertionError("modified held-out response retained stale companion evidence")
    y[0,0] -= .4
    p.response[3,4] += .3
    if witness.check() or measured_companion(p,warm,y,1e-8):
        raise AssertionError("modified independent impulse retained stale companion evidence")
    changed = Probe(p.older,p.current,p.action,.61*p.current+.23*p.older)
    if measured_companion(changed,warm,y,1e-8):
        raise AssertionError("changed calibration slopes still certified the original trajectory")
    other = measured_companion(changed,warm,.61*warm[:,1]+.23*warm[:,0],1e-8)
    if not other or other.statement == witness.statement:
        raise AssertionError("a new compatible parameterization should receive its own evidence")


def replay_development_files(root, report):
    """Read only saved NPZs and replay all development cells and a witnessed companion."""
    verified = 0
    for groups in report["seeds"].values():
        for group in groups.values():
            with np.load(root/group["scoring_ref"],allow_pickle=False) as data:
                names = data["shell_names"].tolist()
                for baseline, candidates in group["sealed_prediction_references"].items():
                    rows = data[group["prediction_index_keys"][baseline]]
                    for family,ref in candidates.items():
                        with np.load(root/ref["file"],allow_pickle=False) as f:
                            values = f["prediction"]
                            if ref["sha256"] != array_hash(values) or f["sha256"].item() != ref["sha256"]:
                                raise AssertionError("archived prediction digest mismatch")
                        for shell, idx in zip(names,rows,strict=True):
                            forecast = values[idx]
                            s = score_predictions(SealedPrediction(forecast,{},array_hash(forecast)),
                                                  data["targets"],data["mask"],data["scale"])
                            if s["nrmse"] != group["shells"][shell]["NRMSE"][baseline][family]:
                                raise AssertionError("archived forecast rows do not reproduce the reported NRMSE")
                            verified += 1
                k = names.index("normal")
                observed = group["shells"]["normal"]["world_decisions"]
                ids = data["world_ids"]
                if [row["world"] for row in observed] != np.unique(ids).tolist():
                    raise AssertionError("world decision ordering mismatch")
                if observed[0]["equivalence_blocks"]:
                    rows = np.flatnonzero(ids == observed[0]["world"])
                    p = Probe(data["pulse_older"],data["pulse_current"],data["pulse_action"],data["pulse_response"][k])
                    y = data["targets"][rows]
                    y[:,0] = data["matched_response"][k,rows]
                    if (not data["pulse_valid"][k].all() or not data["matched_response_valid"][k,rows].all()
                            or not measured_companion(p,data["online_prefix"][k,rows],y,.00010001)):
                        raise AssertionError("archived public witness is not reproducible")
    return verified


if __name__ == "__main__":
    import argparse
    from benchmark_views import frozen_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development",action="store_true",required=True)
    parser.parse_args()
    certificate_mutations()
    paths = {p.parent.name[:2]:p for p in (ROOT/"equations").glob("B*/inverse_id.py")}
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(frozen_config(),paths,tmp,development=True)
        verified = replay_development_files(Path(tmp),result)
    print("Development shell controls:",result["passed"],"archived cell scores:",verified)
