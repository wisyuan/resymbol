"""P16 matched interventions, blind predictions and world-level adjudication."""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark_views import supervised_view
from blind_acceptance import acceptance_by_world, count_rate
from blind_evaluator import (all_pair_intervals, decide, fit_and_predict, paired_gap,
                             rng_streams, save_predictions, score_predictions, training_scale)
from inverse_id_schema import json_bytes
from protocol_fixtures import (Probe, affine_trace, binary_probe, binary_table_check, companion_witness,
                               dense_probe, exclusion_witnesses, history_collision, mixed_witness,
                               scalar_twins, square_probe, summarize_probes, wire)


@dataclass
class Experiment:
    train: dict
    request: dict
    targets: np.ndarray
    worlds: np.ndarray
    # probes and systems are descriptions of public, independently reset
    # interventions. Origin labels and expected verdicts have no fields here.
    probes: list = field(default_factory=list)
    public_basis: dict | None = None
    fixed_ranges: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    followup_request: dict | None = None


def zeros(n, t):
    return np.zeros((n,t), dtype=int)


def cube_update(x, actions):
    result = x.copy()
    result[:,3] = (np.sum(x[:,:3],axis=1) + actions) % 2
    return result


def dense_update(x):
    return .4*x+.2*np.sum(x,axis=1,keepdims=True)+.3


def geometric_experiment(kind, train_rng, test_rng, ntrain, nworlds, h, bound):
    dim = 8
    x = train_rng.integers(2,size=(ntrain,dim)).astype(float)
    actions = train_rng.integers(2,size=(ntrain,h+1))
    if kind == "outside":
        x = train_rng.uniform(-1.,1.,size=x.shape)
    path = [x]
    for t, u in enumerate(actions.T):
        if kind == "outside":
            x = np.repeat(x[:,1:2]**2,dim,axis=1)
        elif kind == "hybrid" and t >= 4:
            x = dense_update(x)
        else:
            x = cube_update(x,u)
        path.append(x)
    observed = np.stack(path,axis=1)
    observed += train_rng.uniform(-bound,bound,observed.shape)
    train = supervised_view(observed,actions)
    arms, ys, ids, designs, offsets = [], [], [], [], []
    for w in range(nworlds):
        older = test_rng.uniform(-1.,1.,dim)
        segments = {0: square_probe(older,bound,test_rng) if kind == "outside" else
                    binary_probe(older,bound,test_rng)}
        if kind == "hybrid":
            segments[4] = dense_probe(older,bound,test_rng)
        designs.append(segments)
        for window, p in segments.items():
            trajectory = []
            x = p.current.copy()
            for j in range(h):
                if kind == "outside":
                    x = np.repeat(x[:,1:2]**2,dim,axis=1)
                elif kind == "hybrid" and window+j >= 4:
                    x = dense_update(x)
                else:
                    x = cube_update(x,np.zeros(len(x)))
                trajectory.append(x+test_rng.uniform(-bound,bound,x.shape))
            trajectory[0] = p.response
            arms.append(np.stack([p.older,p.current],axis=1))
            ys.append(np.stack(trajectory,axis=1))
            ids.extend([w]*len(x))
            offsets.extend([window]*len(x))
    request = wire(np.concatenate(arms),zeros(len(ids),h+2))
    request["times"] = request["times"]+np.array(offsets)[:,None,None]
    categorical = {j:1. for j in range(dim)} if kind == "parity" else {}
    return Experiment(train,request,np.concatenate(ys),np.array(ids),designs,fixed_ranges=categorical)


def scalar_experiment(kind, train_rng, test_rng, ntrain, nworlds, h, bound):
    size = h+2
    if kind == "twins":
        training,_ = scalar_twins(train_rng.normal(size=(ntrain,2)),size+1)
        training += train_rng.uniform(-bound,bound,training.shape)
        initial = test_rng.normal(size=(nworlds,2))
        first, second = scalar_twins(initial,size)
        noise = test_rng.uniform(-bound,bound,first.shape)
        first, second = first+noise, second+noise
        # Both independently implemented sources contribute measured trajectories.
        # Their private labels are opened later, after all decisions are sealed.
        paths = np.stack([first,second],axis=1).reshape(-1,size,1)
        obs = paths[:,:2]
        y = paths[:,2:]
        train = supervised_view(training,zeros(ntrain,size))
        req = wire(obs,zeros(len(obs),size))
        # Public exact actuator basis responses determine the common coefficient
        # pair. The companion realization is a candidate representation; the
        # identity is for all real initial pairs and the stated common noise law.
        basis = np.array([[0.,1.],[1.,0.]])
        response, lifted = scalar_twins(basis,3)
        return Experiment(train,req,y,np.repeat(np.arange(nworlds),2),
                          public_basis={"resets_oldest_first":basis.tolist(),
                                        "lag_next":response[:,2,0].tolist(),
                                        "companion_projected_next":lifted[:,2,0].tolist(),
                                        "input":"unforced","noise":"common additive output sensor"})
    if kind == "hidden_initial":
        init = train_rng.choice([-1.,1.],size=ntrain)
        current = train_rng.normal(size=ntrain)
        x = np.column_stack([init if j%2 == 0 else current for j in range(size+1)])[:,:,None]
        train = supervised_view(x,zeros(ntrain,size))
        same = np.repeat(test_rng.normal(size=(nworlds,1,1)),2,axis=0)
        signs = np.tile([-1.,1.],nworlds)[:,None]
        targets = np.stack([signs if j%2 == 0 else same[:,-1] for j in range(h)],axis=1)
        revealed = np.concatenate([signs[:,:,None],same],axis=1)
        return Experiment(train,wire(same,zeros(len(same),h+1)),targets,np.repeat(np.arange(nworlds),2),
                          followup_request=wire(revealed,zeros(len(same),h+2)))
    if kind == "rare_trigger":
        # Identity and conditional flip coincide on the entire observed domain.
        x = np.column_stack([np.zeros(ntrain),train_rng.integers(2,size=ntrain),train_rng.normal(size=ntrain)])
        training = np.repeat(x[:,None,:],size+1,axis=1)
        training += train_rng.uniform(-bound,bound,training.shape)
        train = supervised_view(training,zeros(ntrain,size))
        background = test_rng.normal(size=nworlds)
        current = np.column_stack([np.zeros(2*nworlds),np.tile([0,1],nworlds),np.repeat(background,2)])
        obs = np.repeat(current[:,None,:],2,axis=1)
        noise = test_rng.uniform(-bound,bound,(len(current),h,3))
        y = np.repeat(current[:,None,:],h,axis=1)+noise
        # Separate, post-design follow-up, kept out of fits and primary scores.
        extended = current.copy()
        extended[:,0] = 1
        def flip(values):
            return np.column_stack([values[:,0],np.logical_xor(values[:,0],values[:,1]),values[:,2]])
        return Experiment(train,wire(obs,zeros(len(obs),size)),y,np.repeat(np.arange(nworlds),2),
                          fixed_ranges={0:1.,1:1.},diagnostics={
                              "public_resets":current.tolist(),"matching_response":(flip(current)+noise[:,0]).tolist(),
                              "followup_control":extended.tolist(),"followup_response":(flip(extended)+noise[:,0]).tolist()})
    # Coarse observations as measured midpoint of the hard and sigmoid responses.
    # Both sensor-noise intervals contain this response. The fine follow-up
    # distinguishes this fixed sigmoid slope; arbitrary slopes remain unbounded.
    def paths(count, rng):
        sign = rng.choice([-1.,1.],size=count)
        x = np.column_stack([sign*.5,rng.uniform(-.5,.5,count)])
        hard = (x[:,0]>0).astype(float)
        soft = 1/(1+np.exp(-40*x[:,0]))
        nxt = np.column_stack([x[:,0],(hard+soft)/2])
        return np.concatenate([x[:,None],np.repeat(nxt[:,None],size,axis=1)],axis=1),float(max(abs(hard-soft)))
    train_x,_ = paths(ntrain,train_rng)
    dev_x,gap = paths(nworlds,test_rng)
    train = supervised_view(train_x,zeros(ntrain,size))
    obs = dev_x[:,:2]
    fine = [float(1/(1+np.exp(40*.5/2**k))) for k in range(4)]
    return Experiment(train,wire(obs,zeros(nworlds,size)),dev_x[:,2:size],np.arange(nworlds),
                      diagnostics={"half_gap_design":[.5/2**k for k in range(4)],
                                   "fixed_sigmoid_arms":fine,"measured_coarse":dev_x[:,2,1].tolist()})


def wrong_controls(train_rng,test_rng,ntrain,nworlds,h,bound):
    size = h+2
    acts = train_rng.integers(2,size=(ntrain,size))
    training = affine_trace(train_rng.normal(size=(ntrain,2)),acts)
    training += train_rng.uniform(-bound,bound,training.shape)
    train = supervised_view(training,acts)
    scheduled = np.stack([test_rng.permutation(np.arange(h+1)%2) for _ in range(nworlds)])
    latent = affine_trace(test_rng.normal(size=(nworlds,2)),scheduled)
    observed = latent+test_rng.uniform(-bound,bound,latent.shape)
    u = np.column_stack([np.zeros(nworlds,dtype=int),scheduled])
    wrong = u.copy()
    wrong[:,2:] = 1-wrong[:,2:]
    ops = np.stack([u,wrong],axis=1).reshape(-1,size)
    return Experiment(train,wire(np.repeat(observed[:,:2],2,axis=0),ops),
                      np.repeat(observed[:,2:],2,axis=0),np.repeat(np.arange(nworlds),2))


def public_interface_control(rng,n,bound):
    """An independent pass-through sensor replay checks labels, readout and noise."""
    x = rng.normal(size=(n,8))
    # Calibrate with separately actuated basis positions routed through the
    # same eight labelled sensor channels used for structural interventions.
    calibration = np.broadcast_to(np.eye(8),(n,8,8))+x[:,None,:]
    baseline = x+rng.uniform(-bound,bound,x.shape)
    measured = calibration+rng.uniform(-bound,bound,calibration.shape)
    errors = np.max(abs(measured-baseline[:,None,:]-np.eye(8)),axis=(1,2))
    return errors


def private_generators(seed, development):
    streams = rng_streams(seed)
    if development:
        base = streams["calibration"].integers(2**32,size=3)
        return tuple(np.random.default_rng(i) for i in base)
    return streams["train"],streams["test"],streams["intervention"]


def observed_evidence(data,bound,followup_seals,scale):
    """Compute evidence from the measured responses only after prediction sealing."""
    evidence = {}
    system = None
    supported = {int(w):False for w in np.unique(data.worlds)}
    if data.public_basis is not None:
        registration = data.public_basis
        inputs = np.array(registration["resets_oldest_first"])[:,::-1]
        if (registration["input"] != "unforced" or registration["noise"] != "common additive output sensor"
                or np.linalg.matrix_rank(inputs) != 2):
            raise ValueError("uninterpretable public basis or noise coupling")
        direct = np.linalg.solve(inputs,registration["lag_next"])
        lifted = np.linalg.solve(inputs,registration["companion_projected_next"])
        system = direct,np.vstack([lifted,[1.,0.]]),[1.,0.],np.eye(2)
        # Propagate input uncertainty from the two noisy initialization samples,
        # then add the independent output-sensor bound to each observed target.
        previous,latest = data.request["obs"][:,0,0],data.request["obs"][:,1,0]
        r0,r1 = bound,bound
        unmodelled = []
        for step in range(data.targets.shape[1]):
            nxt = direct[0]*latest+direct[1]*previous
            radius = abs(direct[0])*r1+abs(direct[1])*r0
            unmodelled.append(abs(nxt-data.targets[:,step,0])-(radius+bound))
            previous,latest,r0,r1 = latest,nxt,r1,radius
        excess = np.stack(unmodelled,axis=1)
        for w in supported:
            supported[w] = bool(np.max(excess[data.worlds == w]) <= 1e-12)
        evidence.update(public_basis=registration,identified_coefficients=direct.tolist(),
                        max_response_excess=float(np.max(excess)),
                        paired_measured_gap=float(np.max(abs(data.targets[::2]-data.targets[1::2]))),
                        common_initial_gap=float(np.max(abs(data.request["obs"][::2]-data.request["obs"][1::2]))))
    if data.followup_request is not None:
        responses = {}
        earlier = data.followup_request["obs"]
        mask = data.followup_request["mask"][:,earlier.shape[1]:]
        follow_scores = {name:score_predictions(sealed,data.targets,mask,scale)
                         for name,sealed in followup_seals.items()}
        for w in np.unique(data.worlds):
            arms = data.worlds == w
            controls = data.request["ops"][arms,1:]
            actual = data.targets[arms,0]
            clipped = history_collision(data.request["obs"][arms,-1],controls,actual,0.)
            revealed = history_collision(earlier[arms],controls,actual,0.)
            signed = actual[1]-actual[0]
            fit = followup_seals["B5"].values[arms,0]
            responses[int(w)] = {"clipped":clipped,"revealed":revealed,
                                 "followup_response_contrast":signed.tolist(),
                                 "b5_first_response_contrast_error":float(np.max(abs(fit[1]-fit[0]-signed))),
                                 "b5_followup_nrmse":float(np.mean(np.array(follow_scores["B5"]["trajectory_mse"])[arms])**.5)}
        evidence.update(history_responses=responses,followup_scores=follow_scores)
    if "public_resets" in data.diagnostics:
        settings = data.diagnostics
        resets, extended = np.asarray(settings["public_resets"]), np.asarray(settings["followup_control"])
        noise = data.targets[:,0]-resets
        evidence.update(covered_trigger_levels=np.unique(resets[:,0]).tolist(),
                        independently_drawn_backgrounds=int(len(np.unique(resets[:,2]))),
                        identity_vs_flip_observed_gap=float(np.max(abs(data.targets[:,0]-settings["matching_response"]))),
                        trigger_followup_gap=float(np.max(abs(extended+noise-settings["followup_response"]))))
    if "measured_coarse" in data.diagnostics:
        x = data.request["obs"][:,-1,0]
        observed = np.array(data.diagnostics["measured_coarse"])
        hard, soft = x>0, 1/(1+np.exp(-40*x))
        radius = float(max(np.max(abs(observed-hard)),np.max(abs(observed-soft))))
        evidence.update(half_gap_design=data.diagnostics["half_gap_design"],
                        paired_response_gaps=data.diagnostics["fixed_sigmoid_arms"],
                        hard_sigmoid_measured_radius=radius,sensor_bound=bound)
    return evidence, system, supported


def assess_world(scores,gaps,selectors,design,system,bound,settings,interfaces_ok):
    world_scores = {k:float(np.mean(np.asarray(s["trajectory_mse"])[selectors])**.5) for k,s in scores.items()}
    exclusions = {}
    mixed = None
    witness = None
    local = {}
    if design:
        if len(design) == 1:
            probe = next(iter(design.values()))
            local = summarize_probes(probe,bound)
            local["feasible_full_cube_table"] = binary_table_check(probe,bound)
            exclusions = exclusion_witnesses(probe,bound)
        else:
            mixed = mixed_witness(design,bound)
            local = {str(pos):summarize_probes(p,bound) for pos,p in design.items()}
    if system is not None:
        structural = companion_witness(*system)
        if structural.check():
            witness = {("B1","B5"):structural}
    decision = decide(world_scores,gaps,absolute_limit=settings["absolute_nrmse"],
                      epsilon=settings["equivalence"],delta=settings["separation"],equivalence=witness,
                      mixed=mixed,exclusions=exclusions,positive_controls_passed=interfaces_ok)
    return {**decision,"intervention_evidence":local,"world_nrmse":world_scores}


def measured_reset_windows(data,rows):
    """Attach actual recorded first responses to the scheduled reset and its lag."""
    if not data.probes:
        return None
    prefix = data.request["obs"].shape[1]
    observed = data.request["obs"][rows]
    window = data.request["times"][rows,0,0]
    action = data.request["ops"][rows,prefix,0]
    response = data.targets[rows,0]
    return {int(k):Probe(observed[window == k,-2],observed[window == k,-1],
                         action[window == k],response[window == k]) for k in np.unique(window)}


def serial_intervals(intervals):
    return {level:{f"{a},{b}":list(values) for (a,b),values in pairs.items()}
            for level,pairs in intervals.items()}


def next_intervention(d,extra):
    if d["verdict"] == "mixed":
        return "Repeat each segment after a reset while shifting the segment boundary."
    if d["verdict"] == "out_of_family":
        return "Add a coordinate-square transition and repeat nonzero second differences and write counts."
    if d["verdict"] == "identified":
        return "Change a read bit while holding the two other bits and the older prefix fixed."
    if d["verdict"] == "observationally_equivalent":
        return "Measure or intervene on an added internal state; scalar outputs under the shared law coincide."
    if "history_responses" in extra:
        return "Reveal the previous signed measurement or measure the missing state before forecasting."
    if "covered_trigger_levels" in extra:
        return "Set the previously unobserved trigger bit to one and compare with its matched reset."
    if "half_gap_design" in extra:
        return "Probe closer to the guard at the same sensor bound and quantify a slope bound."
    return "Increase independent excitation under matched histories."


CASES = ("parity","twins","hidden_initial","rare_trigger","smooth_guard","hybrid","outside","wrong_controls")


def run_challenges(config,candidates,run_dir):
    if set(candidates) != {"B1","B2","B3","B4","B5"}:
        raise ValueError("the interventions require five preregistered candidate files")
    folder = Path(run_dir)/"challenges"
    folder.mkdir(parents=True,exist_ok=True)
    settings = config["statistics"]
    bound = config["noise"]["low_uniform_halfwidth"]
    ntrain,nworlds = config["splits"]["train"],config["splits"]["test"]
    h = config["public_view"]["horizon"]
    development = config.get("calibration_smoke",False)
    cases, seals, refs, interface, followup, extra_refs = {}, {}, {}, {}, {}, {}
    for seed in config["seeds"]:
        tr,te,probe_rng = private_generators(seed,development)
        interface[seed] = public_interface_control(probe_rng,nworlds,bound)
        for kind in CASES:
            params = tr,te,ntrain,nworlds,h,bound
            if kind in ("parity","hybrid","outside"):
                data = geometric_experiment(kind,*params)
            elif kind == "wrong_controls":
                data = wrong_controls(*params)
            else:
                data = scalar_experiment(kind,*params)
            key = seed,kind
            cases[key] = data
            seals[key],refs[key] = {},{}
            followup[key],extra_refs[key] = {},{}
            for name,file in sorted(candidates.items()):
                pred = fit_and_predict(file,data.train,data.request,timeout=config["budget"]["fit_cpu_seconds"])
                path = folder/f"{seed}_{kind}_{name}.npz"
                save_predictions(path,pred)
                seals[key][name] = pred
                refs[key][name] = str(path.relative_to(folder.parent).as_posix())
                if data.followup_request is not None:
                    rich = fit_and_predict(file,data.train,data.followup_request,timeout=config["budget"]["fit_cpu_seconds"])
                    fpath = folder/f"{seed}_{kind}_extended_{name}.npz"
                    save_predictions(fpath,rich)
                    followup[key][name] = rich
                    extra_refs[key][name] = fpath.relative_to(folder.parent).as_posix()
    # Every prediction in every intervention and seed is sealed before scoring.
    ledger = [{"seed":seed,"experiment":kind,"candidate":name,"prediction":seal.digest,
               "file":refs[seed,kind][name],"followup":extra_refs[seed,kind].get(name),
               "followup_prediction":followup[seed,kind][name].digest if name in followup[seed,kind] else None}
              for (seed,kind),models in seals.items() for name,seal in models.items()]
    (folder/"sealed_predictions.json").write_bytes(json_bytes(ledger))
    checkpoint = config.get("_checkpoint",lambda phase:None)
    checkpoint("predictions")
    grouped, output, pending = {},{},{}
    for (seed,kind),data in cases.items():
        scale = training_scale(data.train["targets"],data.train["mask"],fixed_ranges=data.fixed_ranges)
        prefix = data.request["obs"].shape[1]
        scores = {name:score_predictions(s,data.targets,data.request["mask"][:,prefix:],scale)
                  for name,s in seals[seed,kind].items()}
        intervals = all_pair_intervals(scores,data.worlds,seed=settings["bootstrap_seed"],
                                       resamples=settings["bootstrap_replicates"],confidence=settings["confidence"])
        evidence,system,supported = observed_evidence(data,bound,followup[seed,kind],scale)
        truth_file = folder/f"{seed}_{kind}_scoring.npz"
        extra = {"followup_prefix":data.followup_request["obs"]} if data.followup_request is not None else {}
        np.savez_compressed(truth_file,targets=data.targets,scale=scale,mask=data.request["mask"][:,prefix:],
                            world_ids=data.worlds,public_prefix=data.request["obs"],public_ops=data.request["ops"],
                            public_times=data.request["times"],**extra)
        item = {"candidate_nrmse":{k:s["nrmse"] for k,s in scores.items()},
                "scores":scores,"prediction_files":refs[seed,kind],"normalization_scale":scale.tolist(),
                "scoring_file":truth_file.relative_to(folder.parent).as_posix(),
                "followup_prediction_files":extra_refs[seed,kind],
                "paired_intervals":serial_intervals(intervals), "diagnostics":evidence,
                "trajectories":len(data.worlds),"worlds":nworlds}
        output.setdefault(str(seed),{})[kind] = item
        if kind == "wrong_controls":
            # Only the schedule differs within the pair, truth and prefix coincide.
            m = np.array(scores["B1"]["trajectory_mse"]).reshape(nworlds,2)
            gap = paired_gap(m[:,0],m[:,1],np.arange(nworlds),seed=settings["bootstrap_seed"],
                             resamples=settings["bootstrap_replicates"],confidence=1-(1-settings["confidence"])/10)
            item["wrong_schedule"] = {"correct_nrmse":float(np.mean(m[:,0])**.5),
                "mismatched_nrmse":float(np.mean(m[:,1])**.5),"adjusted_gap":list(gap),
                "world_positive_difference":count_rate((m[:,1]>m[:,0]).tolist())}
            continue
        decisions = {}
        for w in range(nworlds):
            selectors = data.worlds == w
            d = assess_world(scores,intervals["adjusted"],selectors,measured_reset_windows(data,selectors),
                             system if supported[w] else None,bound,settings,bool(interface[seed][w]<=2*bound+1e-12))
            d["next_intervention"] = next_intervention(d,evidence)
            decisions[str(w)] = d
        if system is not None:
            # Grouped twins share the exact public noisy prefix. Swapping their
            # labels/ordering permutes each candidate's already sealed array.
            same = {name:np.array_equal(s.values[::2],s.values[1::2]) for name,s in seals[seed,kind].items()}
            reordered = np.arange(len(data.worlds)).reshape(-1,2)[:,::-1].ravel()
            swap_scores = {name:{**v,"trajectory_mse":np.array(v["trajectory_mse"])[reordered].tolist()}
                           for name,v in scores.items()}
            repeated = all_pair_intervals(swap_scores,data.worlds,seed=settings["bootstrap_seed"],
                                          resamples=settings["bootstrap_replicates"],confidence=settings["confidence"])
            invariant = [assess_world(swap_scores,repeated["adjusted"],data.worlds == w,None,system if supported[w] else None,
                                      bound,settings,True)["equivalence_blocks"] == decisions[str(w)]["equivalence_blocks"]
                         for w in range(nworlds)]
            item["swap"] = {"identical_candidate_predictions":same,"same_blocks":count_rate(invariant)}
        grouped.setdefault(seed,{})[kind] = decisions
        item["decisions"] = decisions
        # The hash seals the evidence and actual decisions before opening labels.
        pending[seed,kind] = hashlib.sha256(json_bytes(decisions)).hexdigest()
        item["decisions_sha256"] = pending[seed,kind]
    with (folder/"sealed_decisions.json").open("w",encoding="utf-8") as f:
        json.dump({str(seed):groups for seed,groups in grouped.items()},f,allow_nan=False,sort_keys=True)
    checkpoint("decisions")
    for seed,groups in grouped.items():
        for kind,decisions in groups.items():
            if pending[seed,kind] != hashlib.sha256(json_bytes(decisions)).hexdigest():
                raise ValueError("modified decisions after sealing")
        result = output[str(seed)]
        result["acceptance"] = acceptance_by_world(groups,config["acceptance"])
        # Open the private compatibility key only now. Each listed family has
        # an explicit compatible realization on that challenge's observable domain.
        known = {"parity":{"B3"},"twins":{"B1","B5"},"hidden_initial":{"B1","B5"},
                 "rare_trigger":{"B1","B2","B3","B4","B5"},"smooth_guard":{"B4"}}
        false_exclusions = {case:sum(bool(set(d["excluded"]) & members) for d in groups[case].values())
                           for case,members in known.items()}
        result["false_certified_exclusions"] = false_exclusions
        hist = result["hidden_initial"]["diagnostics"]["history_responses"].values()
        recall = count_rate([v["clipped"]["worst_absolute_error_lower_bound"]>=1 and
                             v["revealed"]["worst_absolute_error_lower_bound"] == 0 and
                             v["b5_first_response_contrast_error"] < settings["absolute_nrmse"] and
                             v["b5_followup_nrmse"] < settings["absolute_nrmse"] for v in hist])
        wrong = result["wrong_controls"]["wrong_schedule"]
        twins = result["twins"]
        rare = result["rare_trigger"]["diagnostics"]
        smooth = result["smooth_guard"]["diagnostics"]
        if (sum(false_exclusions.values()) > config["acceptance"]["max_false_exclusions_certified"]
                or recall["rate"] < config["acceptance"]["min_true_history_collision_recall"]
                or wrong["adjusted_gap"][0] <= settings["separation"]
                or wrong["correct_nrmse"] >= settings["absolute_nrmse"]
                or not all(twins["swap"]["identical_candidate_predictions"].values())
                or twins["swap"]["same_blocks"]["rate"] != 1 or twins["diagnostics"]["paired_measured_gap"] > 1e-12
                or rare["trigger_followup_gap"] <= 0 or rare["identity_vs_flip_observed_gap"] != 0
                or rare["independently_drawn_backgrounds"] != nworlds
                or smooth["hard_sigmoid_measured_radius"] > bound or smooth["paired_response_gaps"][-1] <= 2*bound):
            raise ValueError("failed an intervention, control or source-label permutation")
        result["history_collision_recall"] = recall
        result["max_labelled_interface_error"] = float(np.max(interface[seed]))
    return {"mode":"calibration smoke" if development else "registered blind test",
            "seeds":output,"confidence_unit":"independent world with all paired arms; cohort gaps shared across world decisions"}
