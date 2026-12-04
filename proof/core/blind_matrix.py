"""Five independently fitted mechanisms on matched public eight-channel experiments."""

import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from benchmark_views import rollout_view, supervised_view, split_summary
from blind_evaluator import (all_pair_intervals, decide, fit_and_predict, rng_streams,
                             save_predictions, score_predictions, training_scale)
from inverse_id_schema import array_hash
from parameter_bounds import parameter_evidence


FAMILIES = ("B1", "B2", "B3", "B4", "B5")


def _public_schedule(rng, n, steps, split):
    word = rng.integers(2, size=(n, steps), dtype=np.int8)
    if split == "test":
        word[:n//2] = np.arange(steps) % 2
    else:
        alternating = np.all(word[:, 1:] != word[:, :-1], axis=1)
        word[alternating, 1] = word[alternating, 0]
    return word


def _transition(family, x, older, action):
    """Evaluator-only labels. Columns 0 through 7 use the same public query basis."""
    u = action[:, None]
    if family == "B1":
        # The two elementary shears do not commute; intercepts are also controlled.
        nxt = .7*x + np.where(u, -.12, .17)
        nxt[:, 0] += .32*(1-action)*x[:, 1]
        nxt[:, 1] += .28*action*x[:, 0]
    elif family == "B2":
        # Two nearest-neighbour transfers on a finite periodic field.
        nxt = .72*x + .24*np.where(u, np.roll(x,-1,axis=1), np.roll(x,1,axis=1))
    elif family == "B3":
        # Public binary levels are +/-0.5. Each action reads two bits, writes one.
        nxt = x.copy()
        left = action == 0
        nxt[left,3] = np.logical_xor(x[left,1]>0, x[left,2]>0)-.5
        nxt[~left,1] = np.logical_xor(x[~left,3]>0, x[~left,4]>0)-.5
    elif family == "B4":
        # The public action selects the affine maps, with side taken from x0.
        side = (x[:,0:1] >= 0)
        offset = (2*side.astype(float)-1) * np.where(u, -.56, .53)
        nxt = np.where(side,.27,.39)*x + offset*np.linspace(1.,.38, x.shape[1])
    else:
        nxt = (.60-.10*u)*x + (-.53+.08*u)*older + .09*(2*u-1)
    return nxt


def _dataset(family, seed, config):
    rngs = rng_streams(seed)
    pub, ids = {}, {}
    prefix = config["public_view"]["prefix"]
    steps = prefix + config["public_view"]["horizon"] - 1
    width = config["public_view"]["integration_width"]
    if (prefix, width) != (2,8):
        raise ValueError("the registered matrix uses a two-point, eight-channel readout")
    noise_width = config["noise"]["low_uniform_halfwidth"]
    for split in ("train", "calibration", "test"):
        n, rng = config["splits"][split], rngs[split]
        # All draws occur unconditionally: initial samples, controls, readout noise
        # and public designs are paired across rows, including alternate private sources.
        x = rng.uniform(-1,1,(n,width))
        older = rng.uniform(-1,1,(n,width))
        centers = rng.integers(width,size=n)
        actions = _public_schedule(rng,n,steps,split)
        noise = rng.uniform(-noise_width,noise_width,(n,steps+1,width))
        if family == "B2":
            active = (np.arange(width)[None,:]-centers[:,None]) % width < 3
            x = x*active
        elif family == "B3":
            x = (x >= 0).astype(float)-.5
        states = [x]
        for a in actions.T:
            older,x = x,_transition(family,x,older,a.astype(int))
            states.append(x)
        clean = np.stack(states,axis=1)
        measured = clean+noise
        ids[split] = [f"{seed}/{split}/{i}" for i in range(n)]
        if split == "test":
            request,targets = rollout_view(measured,actions,prefix)
            pub["request"] = request
            # The scorer receives the closure only after every sealed file exists.
            def open_truth(targets=targets,clean=clean[:,prefix:].copy()):
                return targets,clean
        else:
            pub[split] = supervised_view(measured,actions)
    return pub,ids,open_truth


def _scale(train,config):
    # Both candidate columns and opaque rows use exactly the same normalization
    # rule. Detect the registered two-level code using training targets only.
    y = train["targets"]
    categorical = np.max(np.abs(np.abs(y)-.5),axis=(0,1)) <= config["noise"]["low_uniform_halfwidth"]+1e-12
    fixed = {int(i):1. for i in np.flatnonzero(categorical)}
    return training_scale(y, train["mask"], fixed_ranges=fixed)


def _intervals(scores, world_ids, config):
    stat = config["statistics"]
    return all_pair_intervals(scores, world_ids, seed=stat["bootstrap_seed"],
                              resamples=stat["bootstrap_replicates"], confidence=stat["confidence"])


def _decision(scores, intervals, config):
    stat = config["statistics"]
    # Generic fitted rows do not supply universal structural exclusion witnesses.
    # Structural interventions are scored separately in the intervention challenges.
    return decide({key:val["nrmse"] for key,val in scores.items()},intervals["adjusted"],
                  delta=stat["separation"],epsilon=stat["equivalence"],absolute_limit=stat["absolute_nrmse"])


def _serialize_intervals(intervals):
    return {kind:{"/".join(k):list(v) for k,v in pairs.items()} for kind,pairs in intervals.items()}


def _next_probe(scores,decision,absolute):
    accurate = {c for c,row in scores.items() if row["nrmse"] < absolute}
    if decision["benchmark_winner"] == "B3":
        return "Hold coordinate zero and the older observation fixed. Toggle two input bits on a factorial grid and measure the mixed difference and number of written outputs."
    if decision["benchmark_winner"] == "B4":
        return "At fixed action, bracket the switch with narrower known input pairs. Compare signed jumps to the within-arm slope and sensor-error bounds."
    if "B2" in accurate:
        return "Extend the field support and add labelled queries outside the previously observed span. Freeze the alternative fixed-state dimension for this broader intervention."
    return "Hold current coordinates and the next action fixed while varying the older observation. If companion realizations still agree, measure or intervene on a hidden coordinate."


def _cost(candidate, structure, d):
    """Count fitted representations and operations for one step, excluding Python overhead."""
    if candidate == "B1":
        params = structure["scalar_count"]
        lag = structure["order"]
        op = d*(2*(lag*d+1)-1)
    elif candidate == "B2":
        # The exported implementation performs a dense product despite the sparse support.
        params = sum(np.size(w) for w in structure["row_operators"].values())
        lag,op = 1,d*(2*d-1)
    elif candidate == "B3":
        rules = structure["rules"].values()
        params = 2*d + sum(len(r["table_observations"])*len(r["writes"]) +
                             len(r["joint_reads"])+len(r["writes"]) for r in rules)
        lag = 1
        op = max(d+2*len(r["joint_reads"])+len(r["writes"]) for r in rules)
    elif candidate == "B4":
        params = 1 + sum(np.size(w) for w in structure["coefficients"].values())
        lag,op = 1,1+d*(2*(d+1)-1)
    else:
        params = sum(np.size(w) for w in structure["coefficients"].values())
        lag,op = 2,d*(2*(2*d+1)-1)
    return dict(fitted_scalar_slots=int(params),streaming_state_bytes=8*d*lag,
                per_step_operations=int(op),parameter_bytes_float64_equivalent=8*int(params))


def _dump(path, value):
    text = json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))
    with path.open("x",encoding="utf-8",newline="\n") as f:
        f.write(text+"\n")
    return hashlib.sha256((text+"\n").encode("utf-8")).hexdigest()


def run_matrix(config, candidates, run_dir):
    """Seal all 75 calls before scoring. Interpret rows only after sealing the decisions.

    run_dir is a fresh caller-owned directory. Paths in the return value are relative
    to run_dir. The caller may package it intact, keeping all predictions and targets.
    """
    if set(candidates) != set(FAMILIES):
        raise ValueError("five distinct fitted candidates are required")
    directory = Path(run_dir)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("matrix output directory must be empty")
    # The opaque enumeration is stable for replay; only generator and final unblinding use it.
    permutation = np.random.default_rng(98173).permutation(FAMILIES).tolist()
    opaque = {f"row-{i}":source for i,source in enumerate(permutation)}
    ledger, tasks, manifests, designs = [], {}, {}, {}
    for seed,row_key in itertools.product(config["seeds"],opaque):
        data,ids,opener = _dataset(opaque[row_key],seed,config)
        row_dir = directory / f"seed-{seed}" / row_key
        row_dir.mkdir(parents=True)
        seals, refs, costs = {}, {}, {}
        for candidate in FAMILIES:
            start = time.perf_counter()
            seal = fit_and_predict(candidates[candidate],data["train"],data["request"],
                                   timeout=config["budget"]["fit_cpu_seconds"])
            elapsed = time.perf_counter()-start
            path = row_dir / f"prediction-{candidate}.npz"
            save_predictions(path,seal)
            seals[candidate], refs[candidate] = seal,path.relative_to(directory).as_posix()
            costs[candidate] = _cost(candidate,seal.structure,config["public_view"]["integration_width"])
            costs[candidate]["fit_and_predict_process_wall_seconds"] = elapsed
            if costs[candidate]["fitted_scalar_slots"] > config["budget"]["max_fitted_scalars"]:
                raise ValueError("candidate exceeds the registered parameter budget")
            ledger.append(dict(row=row_key,seed=seed,candidate=candidate,prediction_ref=refs[candidate],
                               sha256=seal.digest))
        scale = _scale(data["train"],config)
        prefix = data["request"]["obs"].shape[1]
        mask = data["request"]["mask"][:,prefix:]
        public_hash = {k:array_hash(a) for k,a in data["request"].items()}
        shared_design = {k:v for k,v in public_hash.items() if k != "obs"}
        if designs.setdefault(seed,shared_design) != shared_design:
            raise ValueError("cross-row public actions, times, masks or queries do not match")
        tasks[seed,row_key] = dict(seals=seals,refs=refs,costs=costs,scale=scale,mask=mask,
            ids=ids,summary=split_summary(ids),opener=opener,row_dir=row_dir,
            parameters={c:parameter_evidence(c,s.structure,data["train"],config["noise"]["low_uniform_halfwidth"])
                        for c,s in seals.items()},
            request_hashes=public_hash,calibration_hash=array_hash(data["calibration"]["targets"]))
    manifests["predictions"] = _dump(directory/"sealed_predictions.json",ledger)
    checkpoint = config.get("_checkpoint", lambda phase: None)
    checkpoint("predictions")
    records, vote_ledger = {}, {}
    for (seed,row_key), task in tasks.items():
        y,clean = task["opener"]()
        mask,scale = task["mask"],task["scale"]
        worlds = task["ids"]["test"]
        scores = {c:score_predictions(s,y,mask,scale) for c,s in task["seals"].items()}
        intervals = _intervals(scores,worlds,config)
        decision = _decision(scores,intervals,config)
        truth_path = task["row_dir"]/"scoring.npz"
        np.savez_compressed(truth_path,targets=y,clean=clean,mask=mask,scale=scale,world_ids=np.asarray(worlds))
        records[seed,row_key] = dict(scores=scores,intervals=_serialize_intervals(intervals),decision=decision,
            split_summary=task["summary"],noise_floor_nrmse=float(np.mean(((y-clean)/scale)**2)**.5),
            prediction_refs=task["refs"],truth_ref=truth_path.relative_to(directory).as_posix(),
            costs=task["costs"],request_sha256=task["request_hashes"],
            parameter_evidence=task["parameters"],
            calibration_target_sha256=task["calibration_hash"],train_scale=scale.tolist())
        vote_ledger[f"{seed}/{row_key}"] = decision
    aggregate = {}
    for row_key in opaque:
        world_keys, joined = [], {c:[] for c in FAMILIES}
        for seed in config["seeds"]:
            world_keys.extend(tasks[seed,row_key]["ids"]["test"])
            for c in FAMILIES:
                joined[c].extend(records[seed,row_key]["scores"][c]["trajectory_mse"])
        scores = {}
        for c,mse in joined.items():
            steps = np.array([records[s,row_key]["scores"][c]["step_rmse"] for s in config["seeds"]])
            scores[c] = dict(nrmse=float(np.mean(mse)**.5),trajectory_mse=mse,
                             step_rmse=np.sqrt(np.mean(steps**2,axis=0)).tolist())
        intervals = _intervals(scores,world_keys,config)
        decision = _decision(scores,intervals,config)
        noise = [records[s,row_key]["noise_floor_nrmse"] for s in config["seeds"]]
        aggregate[row_key] = dict(scores=scores,intervals=_serialize_intervals(intervals),decision=decision,
            noise_floor_nrmse=float(np.sqrt(np.mean(np.square(noise)))),
            next_intervention=_next_probe(scores,decision,config["statistics"]["absolute_nrmse"]))
        vote_ledger[f"aggregate/{row_key}"] = decision
    manifests["decisions"] = _dump(directory/"sealed_decisions.json",vote_ledger)
    checkpoint("decisions")
    # This is the first use of source labels by scoring/interpretation code.
    rows = {source:aggregate[k] for k,source in opaque.items()}
    by_seed = {str(seed):{src:records[seed,k] for k,src in opaque.items()} for seed in config["seeds"]}
    for seed in config["seeds"]:
        for src in FAMILIES:
            own = by_seed[str(seed)][src]["scores"][src]
            if own["nrmse"] >= config["statistics"]["absolute_nrmse"] or own["uncovered_trajectories"]:
                raise AssertionError(f"diagonal failed after unblinding: {src}, seed {seed}, {own['nrmse']}")
    manifests["sources"] = _dump(directory/"source_key.json",opaque)
    return dict(nrmse_matrix={src:{c:rows[src]["scores"][c]["nrmse"] for c in FAMILIES} for src in FAMILIES},
                rows=rows,per_seed=by_seed,seeds=config["seeds"],candidate_order=list(FAMILIES),
                sealed_order=dict(stages=["seal every prediction","score and seal decisions","unblind sources"],
                                  sha256=manifests,predictions=len(ledger),decisions=len(vote_ledger)),
                resource_basis="Per-step dense multiply/adds or binary table ops; binary slots in float64 equivalents. "
                               "Wall time includes both worker processes. Streaming state excludes fitted parameters.",
                aggregate_interval_basis="Paired bootstrap of distinct seed/world keys, conditional on these fitted models.")
