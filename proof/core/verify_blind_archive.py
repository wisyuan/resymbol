"""Independently score a sealed P16 archive. This module never runs or fits a candidate."""

from io import BytesIO
import hashlib
import json
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np

from benchmark_views import frozen_config
from blind_acceptance import acceptance_by_world, count_rate, score_verdict
from blind_evaluator import SealedPrediction, all_pair_intervals, decide, paired_gap, score_predictions
from inverse_id_schema import array_hash, json_bytes
from protocol_fixtures import Probe, binary_table_check, exclusion_witnesses, history_collision


FAMILIES = tuple(f"B{i}" for i in range(1,6))
CHALLENGES = ("parity","twins","hidden_initial","rare_trigger","smooth_guard","hybrid","outside","wrong_controls")
SHELLS = ("normal","reverse","stutter","sparse","additive","composed","unplanned","occluded","interacting")
INFORMATIVE = set(SHELLS[:6])
BASELINES = ("raw","online","oracle")


def require(ok, message):
    if not ok:
        raise ValueError(f"P16 archive: {message}")


def keys(mapping, expected, label):
    require(set(mapping) == set(expected), f"{label}: incomplete or unexpected keys")


def near(actual, reported, label):
    a, b = np.asarray(actual,dtype=float), np.asarray(reported,dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a,b,atol=2e-12,rtol=2e-10), f"{label}: numerical mismatch")


def path(part, ref):
    p = PurePosixPath(ref)
    require(not p.is_absolute() and ".." not in p.parts and str(p) == ref, f"invalid {part} reference {ref}")
    return f"{part}/{ref}"


def load_npz(z, member):
    with np.load(BytesIO(z.read(member)),allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def prediction(z, member, digest=None):
    data = load_npz(z,member)
    values = data["prediction"]
    h = array_hash(values)
    require(h == str(data["sha256"]) and (digest is None or digest == h),f"{member}: forecast checksum")
    require(np.isfinite(values).all(),f"{member}: invalid predictions")
    return values


def measured(values,scoring):
    return score_predictions(SealedPrediction(values,{},array_hash(values)),scoring["targets"],
                             scoring["mask"],scoring["scale"])


def verify_scores(calculated, report):
    require(calculated["prediction_sha256"] == report["prediction_sha256"],"score refers to wrong prediction")
    for k in ("trajectory_mse","nrmse","step_rmse","world_rows","uncovered_trajectories","missing_fraction"):
        near(calculated[k],report[k],k)


def worlds(scoring, count):
    ids = scoring["world_ids"]
    y,scale = scoring["targets"],scoring["scale"]
    require(y.ndim == 3 and ids.shape == (len(y),) and len(np.unique(ids))==count,
            "independent-world or trajectory denominator")
    require(scale.shape == (y.shape[-1],) and np.isfinite(scale).all() and np.all(scale>0),
            "missing or zero scale")
    require(np.broadcast_to(scoring["mask"],y.shape).any(axis=(1,2)).all(),"uncovered trajectory")
    return ids


def settings(config):
    s = config["statistics"]
    return dict(seed=s["bootstrap_seed"],resamples=s["bootstrap_replicates"],confidence=s["confidence"])


def intervals(scores,ids,config,report,separator):
    actual = all_pair_intervals(scores,ids,**settings(config))
    keys(report,actual,"paired interval levels")
    for kind,pairs in actual.items():
        keys(report[kind],(separator.join(p) for p in pairs),f"{kind} paired intervals")
        for pair,bounds in pairs.items():
            near(bounds,report[kind][separator.join(pair)],str(pair))
    return actual


def decision(points, gaps, config, **certificates):
    s = config["statistics"]
    return decide(points,gaps,delta=s["separation"],epsilon=s["equivalence"],
                  absolute_limit=s["absolute_nrmse"],**certificates)


def audit_matrix(z,m,config):
    seeds = list(map(str,config["seeds"]))
    n = config["splits"]["test"]
    keys(m["per_seed"],seeds,"matrix seeds")
    require(m["seeds"]==config["seeds"] and tuple(m["candidate_order"])==FAMILIES,"matrix design")
    keys(m["rows"],FAMILIES,"pooled rows")
    keys(m["nrmse_matrix"],FAMILIES,"pooled matrix")
    payloads = {k:z.read(f"matrix/{file}") for k,file in
                (("predictions","sealed_predictions.json"),("decisions","sealed_decisions.json"),("sources","source_key.json"))}
    for k,raw in payloads.items():
        require(hashlib.sha256(raw).hexdigest()==m["sealed_order"]["sha256"][k],f"matrix {k} manifest")
    source = json.loads(payloads["sources"])
    keys(source.values(),FAMILIES,"source key")
    reverse = {v:k for k,v in source.items()}
    manifest = json.loads(payloads["predictions"])
    booked = {(str(e["seed"]),e["row"],e["candidate"]):e for e in manifest}
    require(len(manifest)==len(booked)==25*len(seeds),"matrix prediction ledger")
    decisions = json.loads(payloads["decisions"])
    require(len(decisions)==5*(len(seeds)+1),"matrix decision ledger")
    combined = {}
    for seed in seeds:
        rows = m["per_seed"][seed]
        keys(rows,FAMILIES,"matrix rows")
        for branch,r in rows.items():
            opaque = reverse[branch]
            t = load_npz(z,path("matrix",r["truth_ref"]))
            ids = worlds(t,n)
            require(len(ids)==n and t["targets"].shape==(n,config["public_view"]["horizon"],8),"matrix shape")
            keys(r["scores"],FAMILIES,"matrix scores")
            keys(r["prediction_refs"],FAMILIES,"matrix predictions")
            require(len(set(r["prediction_refs"].values()))==5,"reused matrix file")
            scores = {}
            for c in FAMILIES:
                ref = r["prediction_refs"][c]
                ledger = booked[seed,opaque,c]
                require(ledger["prediction_ref"]==ref,"matrix reference differs from sealed ledger")
                v = prediction(z,path("matrix",ref),ledger["sha256"])
                scores[c] = measured(v,t)
                verify_scores(scores[c],r["scores"][c])
            require(scores[branch]["nrmse"]<config["statistics"]["absolute_nrmse"],"diagonal limit")
            near(np.sqrt(np.mean(((t["clean"]-t["targets"])/t["scale"])**2)),r["noise_floor_nrmse"],"noise floor")
            gap = intervals(scores,ids,config,r["intervals"],"/")
            verdict = decision({c:x["nrmse"] for c,x in scores.items()},gap["adjusted"],config)
            require(verdict==r["decision"]==decisions[f"{seed}/{opaque}"],"matrix verdict")
            combined.setdefault(branch,[]).append((ids,scores))
    for branch,parts in combined.items():
        row = m["rows"][branch]
        ids = np.concatenate([w for w,_ in parts])
        require(len(np.unique(ids))==n*len(seeds),"pooled worlds not independent")
        keys(m["nrmse_matrix"][branch],FAMILIES,"matrix columns")
        keys(row["scores"],FAMILIES,"pooled score columns")
        scores = {}
        for c in FAMILIES:
            loss = np.concatenate([s[c]["trajectory_mse"] for _,s in parts])
            rmse = np.sqrt(loss.mean())
            near(rmse,m["nrmse_matrix"][branch][c],"pooled NRMSE matrix")
            near(rmse,row["scores"][c]["nrmse"],"pooled row NRMSE")
            near(loss,row["scores"][c]["trajectory_mse"],"pooled world losses")
            step = np.sqrt(np.mean(np.square([s[c]["step_rmse"] for _,s in parts]),axis=0))
            near(step,row["scores"][c]["step_rmse"],"pooled step errors")
            scores[c] = dict(trajectory_mse=loss.tolist(),nrmse=float(rmse))
        gap = intervals(scores,ids,config,row["intervals"],"/")
        verdict = decision({c:x["nrmse"] for c,x in scores.items()},gap["adjusted"],config)
        require(row["decision"]==verdict==decisions[f"aggregate/{reverse[branch]}"],"pooled matrix verdict")


def hidden_recall(scoring, report, long_rows, follow, config):
    p,ops,y = scoring["public_prefix"],scoring["public_ops"],scoring["targets"]
    result = []
    for w in np.unique(scoring["world_ids"]):
        rows = scoring["world_ids"]==w
        require(rows.sum()==2,"hidden twins require two arms")
        u = ops[rows,1:]
        v = y[rows,0]
        short = history_collision(p[rows,-1],u,v,0.)
        rich = history_collision(long_rows[rows],u,v,0.)
        d = report["diagnostics"]["history_responses"]
        d = d[str(w)] if str(w) in d else d[int(w)]
        require(short==d["clipped"] and rich==d["revealed"],"history collision changed")
        contrast = float(np.max(abs(np.diff(follow[rows,0],axis=0)-np.diff(v,axis=0))))
        near(contrast,d["b5_first_response_contrast_error"],"history contrast")
        loss = np.asarray(report["diagnostics"]["followup_scores"]["B5"]["trajectory_mse"])
        score = np.sqrt(np.mean(loss[rows]))
        near(score,d["b5_followup_nrmse"],"history follow-up fit")
        limit = config["statistics"]["absolute_nrmse"]
        result.append(short["worst_absolute_error_lower_bound"] >= 1 and
                      rich["worst_absolute_error_lower_bound"]==0 and contrast<limit and score<limit)
    return count_rate(result)


def challenge_decision(t, kind, report, w, scores, adjusted, config):
    """Build the intervention certificate again from the archive's public resets and responses."""
    from blind_challenges import assess_world
    rows = t["world_ids"]==w
    warm,y = t["public_prefix"][rows],t["targets"][rows]
    bound = config["noise"]["low_uniform_halfwidth"]
    design,system = None,None
    if kind in ("parity","outside","hybrid"):
        if "public_times" in t:
            window = t["public_times"][rows,0,0]
        elif config.get("calibration_smoke"):
            # Older development artifacts stored the public actuator order only:
            # eight binary resets followed by the independently reset dense window.
            window = np.zeros(len(y),dtype=int)
            if kind=="hybrid":
                window[8:] = 4
        else:
            raise ValueError("formal geometric intervention missing public window times")
        keys(np.unique(window),[0,4] if kind=="hybrid" else [0],"scheduled intervention windows")
        action = t["public_ops"][rows,warm.shape[1],0]
        design = {int(k):Probe(warm[window==k,-2],warm[window==k,-1],action[window==k],
                                y[window==k,0]) for k in np.unique(window)}
    if kind=="twins":
        basis = report["diagnostics"]["public_basis"]
        dims = np.asarray(basis["resets_oldest_first"])[:,::-1]
        a,b = np.linalg.solve(dims,basis["lag_next"])
        other = np.linalg.solve(dims,basis["companion_projected_next"])
        require(np.allclose([a,b],[.8,-.15],atol=1e-12,rtol=0),"registered twin reset coefficients")
        last,cur = warm[:,0,0],warm[:,1,0]
        r0,r1 = bound,bound
        for k in range(y.shape[1]):
            last,cur = cur,a*cur+b*last
            r0,r1 = r1,abs(a)*r1+abs(b)*r0
            require(np.max(abs(y[:,k,0]-cur))<=r1+bound+1e-12,"twin forecast outside noise coupling")
        system = np.array([a,b]),np.vstack([other,[1.,0.]]),[1.,0.],np.eye(2)
    return assess_world(scores,adjusted,rows,design,system,bound,config["statistics"],True)


def audit_challenges(z,part,config):
    seeds = list(map(str,config["seeds"]))
    keys(part["seeds"],seeds,"challenge seeds")
    n = config["splits"]["test"]
    booked = json.loads(z.read("challenges/challenges/sealed_predictions.json"))
    ledger = {(str(e["seed"]),e["experiment"],e["candidate"]):e for e in booked}
    require(len(ledger)==len(booked)==len(seeds)*len(CHALLENGES)*5,"intervention ledger")
    sealed = json.loads(z.read("challenges/challenges/sealed_decisions.json"))
    for seed in seeds:
        payload = part["seeds"][seed]
        verified = {}
        for kind in CHALLENGES:
            r = payload[kind]
            keys(r["candidate_nrmse"],FAMILIES,"challenge numeric columns")
            keys(r["scores"],FAMILIES,"challenge score columns")
            keys(r["prediction_files"],FAMILIES,"challenge prediction columns")
            t = load_npz(z,path("challenges",r["scoring_file"]))
            ids = worlds(t,n)
            near([len(ids),n],[r["trajectories"],r["worlds"]],"challenge denominator")
            near(t["scale"],r["normalization_scale"],"challenge scale")
            scores, pred = {}, {}
            for c in FAMILIES:
                entry = ledger[seed,kind,c]
                ref = r["prediction_files"][c]
                require(entry["file"]==ref,"intervention reference differs from manifest")
                pred[c] = prediction(z,path("challenges",ref),entry["prediction"])
                scores[c] = measured(pred[c],t)
                verify_scores(scores[c],r["scores"][c])
                near(scores[c]["nrmse"],r["candidate_nrmse"][c],"challenge NRMSE")
            gaps = intervals(scores,ids,config,r["paired_intervals"],",")
            if kind=="wrong_controls":
                l = np.asarray(scores["B1"]["trajectory_mse"]).reshape(n,2)
                kw = settings(config)
                kw["confidence"] = 1-(1-kw["confidence"])/10
                gap = paired_gap(l[:,0],l[:,1],np.arange(n),**kw)
                x = r["wrong_schedule"]
                near(gap,x["adjusted_gap"],"incorrect controls interval")
                near(np.sqrt(l.mean(axis=0)),[x["correct_nrmse"],x["mismatched_nrmse"]],"incorrect controls NRMSE")
                require(gap[0]>config["statistics"]["separation"],"control mismatch not detected")
                continue
            decisions = r["decisions"]
            keys(decisions,map(str,np.unique(ids)),"challenge world verdicts")
            require(json_bytes(sealed[seed][kind])==json_bytes(decisions) and
                    hashlib.sha256(json_bytes(decisions)).hexdigest()==r["decisions_sha256"],"changed challenge verdict")
            for w in np.unique(ids):
                d = decisions[str(w)]
                replayed = challenge_decision(t,kind,r,w,scores,gaps["adjusted"],config)
                for key in ("verdict","benchmark_winner","compatible","unresolved","excluded","segments",
                            "equivalence_blocks","intervention_evidence"):
                    require(json_bytes(replayed[key])==json_bytes(d[key]),f"unverified {kind}/{w}: {key}")
                keys(d["world_nrmse"],FAMILIES,"world fits")
                for c in FAMILIES:
                    near(np.sqrt(np.mean(np.array(scores[c]["trajectory_mse"])[ids==w])),
                         d["world_nrmse"][c],"challenge world fit")
            verified[kind] = decisions
            if kind=="twins":
                require(all(np.array_equal(v[::2],v[1::2]) for v in pred.values()),"private relabel changed predictions")
                # Independently implemented companion matrix products and scalar recurrence use
                # the same noise, with the frozen 1e-12 floating-point tolerance on targets.
                require(np.max(abs(t["targets"][::2]-t["targets"][1::2]))<=1e-12,"twins differ")
            if kind=="hidden_initial":
                keys(r["followup_prediction_files"],FAMILIES,"history extended predictions")
                for c in FAMILIES:
                    e = ledger[seed,kind,c]
                    ref = r["followup_prediction_files"][c]
                    require(ref==e["followup"],"history follow-up reference")
                    v = prediction(z,path("challenges",ref),e["followup_prediction"])
                    verify_scores(measured(v,t),r["diagnostics"]["followup_scores"][c])
                    if c=="B5":
                        recall = hidden_recall(t,r,t["followup_prefix"],v,config)
                        require(recall==payload["history_collision_recall"] and
                                recall["rate"]>=config["acceptance"]["min_true_history_collision_recall"],
                                "true history recall below threshold")
        require(acceptance_by_world(verified,config["acceptance"])==payload["acceptance"],"challenge acceptance changed")
        allowed = dict(parity=["B3"],twins=["B1","B5"],hidden_initial=["B1","B5"],
                       rare_trigger=FAMILIES,smooth_guard=["B4"])
        false = {k:sum(bool(set(d["excluded"])&set(c)) for d in verified[k].values()) for k,c in allowed.items()}
        require(false==payload["false_certified_exclusions"] and
                sum(false.values())<=config["acceptance"]["max_false_exclusions_certified"],"false structural exclusion")


def replay_shell_world(t, k, rows, scores, gaps, config):
    from blind_shells import measured_companion
    bound = config["noise"]["low_uniform_halfwidth"] + 1e-8
    warm = t["reset_prefix"][rows]
    local = t["online_prefix"][k,rows]
    response = t["matched_response"][k,rows]
    action = t["matched_action"][rows]
    full = bool(t["prefix_valid"][k,rows].all() and t["matched_response_valid"][k,rows].all())
    err = float(np.max(abs(warm-local)))
    points = {c:float(np.sqrt(np.mean(np.array(s["trajectory_mse"])[rows]))) for c,s in scores.items()}
    certs, equality = {}, {}
    if full and err<1e-8:
        probe = Probe(warm[:,0],warm[:,1],action,response)
        if binary_table_check(probe,bound):
            certs = exclusion_witnesses(probe,bound)
        if t["pulse_valid"][k].all() and not ({"B1","B5"} & set(certs)):
            pulses = Probe(t["pulse_older"],t["pulse_current"],t["pulse_action"],t["pulse_response"][k])
            y = t["targets"][rows].copy()
            y[:,0] = response
            witness = measured_companion(pulses,local,y,bound)
            if witness is not None:
                equality["B1","B5"] = witness
    result = decision(points,gaps,config,exclusions=certs,equivalence=equality)
    short = history_collision(local[:,-1],action,response,bound)
    rich = history_collision(local,action,response,bound)
    lower = short["worst_absolute_error_lower_bound"]
    recovered = bool(full and lower>.05 and rich["response_diameter"]==0 and points["B5"]<config["statistics"]["absolute_nrmse"])
    return {**result,"covered":full,"reset_roundtrip_error":err,"collision_lower_bound":lower,"rich_prefix_resolves":recovered}


def audit_shells(z,part,config,*,dev=False):
    seeds = list(map(str,config["seeds"]))
    keys(part["seeds"],seeds,"shell seeds")
    require(tuple(part["shells"])==SHELLS,"registered shell set")
    n = config["splits"]["test"]
    history_limit = config["acceptance"]["min_true_history_collision_recall"]
    excess_limit = config["challenges"]["shells"]["max_excess_nrmse_informative"]
    directory = "shell-dev" if dev else "shell-predictions"
    sealed = json.loads(z.read(f"shells/{directory}/sealed_decisions.json"))
    keys(sealed,seeds,"shell decision seals")
    for seed,groups in part["seeds"].items():
        keys(groups,("parity","history"),"shell experiments")
        for task,group in groups.items():
            keys(group["shells"],SHELLS,"shell arm coverage")
            ref = group["scoring_ref"]
            t = load_npz(z,path("shells",ref))
            require(tuple(t["shell_names"])==SHELLS,"archive shell order")
            ids = worlds(t,n)
            refs = group["sealed_prediction_references"]
            keys(refs,BASELINES,"shell prediction baselines")
            lookup = {}
            N,H,d = t["targets"].shape
            require(H==config["public_view"]["horizon"] and d==8,"shell shape")
            for b in BASELINES:
                keys(refs[b],FAMILIES,"shell prediction columns")
                index = t[f"{b}_prediction_indices"]
                expected = (np.broadcast_to(np.arange(N), (len(SHELLS),N)) if b=="oracle"
                            else np.arange(len(SHELLS)*N).reshape(len(SHELLS),N))
                require(np.array_equal(index,expected),"shell-to-trajectory index")
                lookup[b] = {}
                for c,v in refs[b].items():
                    values = prediction(z,path("shells",v["file"]),v["sha256"])
                    require(values.shape == (N if b=="oracle" else len(SHELLS)*N,H,d),"shell forecast shape")
                    lookup[b][c] = values
            for k,shell in enumerate(SHELLS):
                r = group["shells"][shell]
                saved = sealed[seed][task]["shells"][shell]
                require(json_bytes(saved["world_decisions"])==json_bytes(r["world_decisions"]),"changed shell verdicts")
                near([N,n],[r["trajectories"],r["independent_worlds"]],"shell denominator")
                for name in ("NRMSE","step_rmse"):
                    keys(r[name],BASELINES,f"shell {name} baselines")
                scores = {}
                for b in BASELINES:
                    rows = t[f"{b}_prediction_indices"][k]
                    scores[b] = {}
                    for name in ("NRMSE","step_rmse"):
                        keys(r[name][b],FAMILIES,f"shell {name} estimates")
                    for c in FAMILIES:
                        s = measured(lookup[b][c][rows],t)
                        near(s["nrmse"],r["NRMSE"][b][c],"shell forecast NRMSE")
                        near(s["step_rmse"],r["step_rmse"][b][c],"shell forecast steps")
                        scores[b][c] = s
                gaps = all_pair_intervals(scores["online"],ids,**settings(config))["adjusted"]
                keys(r["online_adjusted_pair_gap"],("/".join(p) for p in gaps),"shell adjusted intervals")
                for p,ci in gaps.items():
                    near(ci,r["online_adjusted_pair_gap"]["/".join(p)],"shell adjusted interval")
                keys(r["online_minus_oracle"],FAMILIES,"shell acquisition gaps")
                for c in FAMILIES:
                    a,b = scores["oracle"][c],scores["online"][c]
                    delta = b["nrmse"]-a["nrmse"]
                    ci = paired_gap(a["trajectory_mse"],b["trajectory_mse"],ids,**settings(config))
                    near(delta,r["online_minus_oracle"][c]["point"],"online minus oracle point")
                    near(ci,r["online_minus_oracle"][c]["paired_ci95"],"online minus oracle CI")
                    require(shell not in INFORMATIVE or delta<=excess_limit,"informative shell exceeds .02 budget")
                require(len(r["world_decisions"])==n,"shell world verdict count")
                outcomes,history,errors = [],[],0
                good = shell in INFORMATIVE
                for w,claimed in zip(np.unique(ids),r["world_decisions"],strict=True):
                    require(w==claimed["world"],"shell world key")
                    drow = replay_shell_world(t,k,ids==w,scores["online"],gaps,config)
                    for attr in drow:
                        if attr in ("collision_lower_bound","reset_roundtrip_error"):
                            near(drow[attr],claimed[attr],attr)
                        else:
                            require(json_bytes(drow[attr])==json_bytes(claimed[attr]),f"shell world {w}: {attr}")
                    expected = ("parity" if task=="parity" else "twins") if good else "occluded"
                    outcomes.append(drow["covered"]==good and score_verdict(expected,drow))
                    allowed = {"B3"} if task=="parity" else {"B1","B5"}
                    errors += bool(allowed & set(drow["excluded"]))
                    history.append(drow["rich_prefix_resolves"])
                rate = count_rate(outcomes)
                gate = "min_positive_identification_rate" if good else "min_inconclusive_rate_insufficient"
                require(rate==r["decision_rate"] and rate["rate"]>=config["acceptance"][gate],"shell acceptance")
                require(errors==r["false_structural_exclusions"]==0,"shell false exclusion")
                if good and task=="history":
                    recall = count_rate(history)
                    require(recall==r["history_collision_recall"] and recall["rate"]>=history_limit,"shell history recall")


def audit_archive(result, zip_path):
    """Reconstruct the registered metrics and acceptance from a completed packed run."""
    config = frozen_config()
    require(result["challenges"]["mode"]=="registered blind test" and result["shells"]["development"] is False,
            "development artifact in formal report")
    with ZipFile(zip_path) as archive:
        members = archive.namelist()
        require(len(set(members))==len(members),"duplicate archive member names")
        audit_matrix(archive,result["matrix"],config)
        audit_challenges(archive,result["challenges"],config)
        audit_shells(archive,result["shells"],config)
    return True
