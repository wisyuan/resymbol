"""Evaluator-owned, four-dimensional band-limited affine-flow experiment."""
from pathlib import Path
import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import linear_sum_assignment

from benchmark_views import rollout_view, supervised_view
from blind_evaluator import fit_and_predict, paired_gap, score_predictions


def operators():
    diag = np.array([-.08, -.15, -.23, -.34])
    g = np.zeros((2, 5, 5))
    g[0,:4,:4] = np.diag(diag)+np.diag([.3,-.2,.23], 1)
    g[1,:4,:4] = np.diag(diag[::-1])+np.diag([-.24,.22,.18], -1)
    g[:,:4,4] = [[.14,-.09,.1,0],[-.1,.15,0,-.12]]
    return g, np.stack([expm(v) for v in g])


def generate_benchmark_dataset(config, rngs):
    g, matrices = operators()
    total = config["public_view"]["prefix"]+config["public_view"]["horizon"]
    bound = config["noise"]["low_uniform_halfwidth"]
    data = {"world_ids": {}, "generators": g, "true_maps": matrices}
    for split in ("train","calibration","test"):
        count, rng = config["splits"][split], rngs[split]
        acts = rng.integers(0, 2, size=(count,total-1))
        if split == "test":
            acts[:,:3], acts[:,-1] = 1, 0
        else:
            acts[np.all(acts[:,:3] == 1, axis=1), 0] = 0
        x = rng.uniform(-1.5,1.5,(count,4))
        path = [x]
        for a in acts.T:
            x = np.einsum("wij,wj->wi", matrices[a,:4,:4], x)+matrices[a,:4,4]
            path.append(x)
        trajectory = np.stack(path, axis=1)
        trajectory += rng.uniform(-bound,bound,trajectory.shape)
        if split == "test":
            data["request"], data["targets"] = rollout_view(trajectory,acts,2)
        else:
            data[split] = supervised_view(trajectory,acts)
        data["world_ids"][split] = [f"{config['seed']}/{split}/{i}" for i in range(count)]
    return data


def matched_error(a,b):
    distances = abs(np.asarray(a)[:,None]-np.asarray(b)[None,:])
    row, col = linear_sum_assignment(distances)
    return float(max(distances[row,col]))


def evaluate_identification(data, sealed, scores, scale, config, rngs):
    if sealed.structure["order"] != 1:
        raise AssertionError("spurious hidden lag on full-state affine positive")
    maps = np.stack([np.array(sealed.structure["row_maps"][str(a)]).T for a in (0,1)])
    rng = rngs["intervention"]
    recovered, ranks, log_residuals = [], [], []
    train = data["train"]
    for a in (0,1):
        fitted = np.vstack([maps[a], [0.,0.,0.,0.,1.]])
        log = logm(fitted)
        if np.max(abs(log.imag)) > 1e-7:
            raise AssertionError("principal logarithm left registered real branch")
        log_residuals.append(float(np.linalg.norm(expm(log)-fitted)))
        recovered.append(matched_error(np.linalg.eigvals(log[:4,:4]),
                                       np.linalg.eigvals(data["generators"][a,:4,:4])))
        inputs = train["obs"][train["ops"][:,:,0] == a]
        ranks.append(int(np.linalg.matrix_rank(np.column_stack([inputs,np.ones(len(inputs))]))))
    words = data["request"]["ops"][:,1:,0]
    trace_errors = []
    for word in words:
        actual, estimate = np.eye(4), np.eye(4)
        for a in word:
            actual = data["true_maps"][a,:4,:4] @ actual
            estimate = maps[a,:,:4] @ estimate
        trace_errors.append(float(abs(np.trace(actual)-np.trace(estimate))))
    leaked_word = bool(set(map(tuple,words)) & set(map(tuple,train["ops"][:,:,0])))
    # Real refit after permuting labels inside each training trajectory.
    wrong = dict(train)
    wrong["ops"] = np.stack([rng.permutation(row) for row in train["ops"]])
    mismatch = fit_and_predict(Path(__file__).with_name("inverse_id.py"), wrong, data["request"])
    bad = score_predictions(mismatch,data["targets"],data["request"]["mask"][:,2:],scale)
    stats = config["statistics"]
    gap = paired_gap(scores["trajectory_mse"],bad["trajectory_mse"],data["world_ids"]["test"],
                     seed=stats["bootstrap_seed"],resamples=stats["bootstrap_replicates"],
                     confidence=1-(1-stats["confidence"])/10)
    rot = np.array([[0.,-2*np.pi],[2*np.pi,0.]])
    alias = float(np.max(abs(expm(rot)-np.eye(2))))
    projected = [np.array([1.,0.]) @ np.linalg.matrix_power(np.diag([.8,b]),8) for b in (.2,.9)]
    hidden = float(np.linalg.norm(projected[0]-projected[1]))
    pred = sealed.structure["scalar_count"]
    if (ranks != [5,5] or max(recovered) >= .05 or max(trace_errors) >= .05 or leaked_word
            or gap[0] <= stats["separation"] or alias > 1e-12 or hidden != 0):
        raise AssertionError((ranks,recovered,max(trace_errors),leaked_word,gap,alias,hidden))
    # Dense homogeneous row (x,1) has five multiplications and four additions
    # for each of four outputs, including multiplication by the literal one.
    step_ops = maps.shape[1]*(2*maps.shape[2]-1)
    return {"parameter_identifiable": True,"parameter_recovery_err": max(recovered),
            "generator_spectral_errors": recovered,"principal_log_residuals":log_residuals,
            "sample_interval":1.,"generator_imaginary_band":[-float(np.pi),float(np.pi)],
            "gauge":"one shared public full-state chart","augmented_training_ranks":ranks,
            "unseen_mixed_word_count":len(set(map(tuple,words))),"max_product_trace_error":max(trace_errors),
            "efficiency_gain":1.,"efficiency":{"baseline_ops":step_ops,"model_ops":step_ops,"baseline_bytes":40*8,"model_bytes":pred*8},
            "negative_controls":{"mismatch":[{"expected":"shuffle increases held-out NRMSE by the separation margin",
                "measured":{"shuffled_nrmse":bad["nrmse"],"adjusted_gap":gap},"passed":True}],
                "nonidentifiability":[{"expected":"out-of-band rotations alias at h=1","measured":{
                    "generator_frequencies":[0.,2*float(np.pi)],"max_sample_gap":alias},"passed":True},
                    {"expected":"second diagonal coefficient unidentifiable","measured":{"compatible_b":[.2,.9],
                    "projection_gap":hidden,"parameter_recovery_err":None},"passed":True}]}}
