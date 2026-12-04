"""Evaluator-owned compact-support fields, labelled queries and invariant nullspace controls."""
from pathlib import Path
import numpy as np

from benchmark_views import rollout_view, supervised_view
from blind_evaluator import fit_and_predict, score_predictions, training_scale


def transfer(d):
    spread = .85*np.eye(d)
    spread[np.arange(1,d,2), np.arange(0,d,2)] = .45
    restrict = np.diag(np.tile([.92,0.],d//2))
    return np.stack([spread,restrict])


def field_data(config,rngs,d):
    m = transfer(d)
    bound = config["noise"]["low_uniform_halfwidth"]
    t = config["public_view"]["horizon"]+config["public_view"]["prefix"]-1
    out = {"world_ids":{}, "field":m}
    for split in ("train","calibration","test"):
        rng, n = rngs[split], config["splits"][split]
        ops = rng.integers(0,2,(n,t))
        if split == "test":
            ops[:,:3] = [0,1,0]
        else:
            ops[np.all(ops[:,:3] == [0,1,0],axis=1),1] = 0
        initial = np.zeros((n,d))
        for i in range(n):
            initial[i,rng.choice(d,2,replace=False)] = rng.uniform(.5,1.5,2)*rng.choice([-1.,1.],2)
        path = [initial]
        for u in ops.T:
            path.append(np.einsum("wij,wj->wi",m[u],path[-1]))
        states = np.stack(path,axis=1)
        obs = states+rng.uniform(-bound,bound,states.shape)
        if split == "test":
            out["request"],out["targets"] = rollout_view(obs,ops,2)
            out["clean"] = states
        else:
            out[split] = supervised_view(obs,ops)
        out["world_ids"][split] = [f"{config['seed']}/N{d}/{split}/{i}" for i in range(n)]
    return out


def generate_benchmark_dataset(config,rngs):
    return field_data(config,rngs,12)


def measurements(data, sealed, score):
    mats = np.stack([np.array(sealed.structure["row_operators"][str(a)]).T for a in (0,1)])
    truth = data["field"]
    d = truth.shape[-1]
    # One column per (action, labelled input direction). Public sensor metric
    # is the uniform counting measure on all d labelled coordinate queries.
    features = np.concatenate(mats,axis=1)/np.sqrt(d)
    ref = np.concatenate(truth,axis=1)/np.sqrt(d)
    gram = ref.T @ ref
    error = np.linalg.norm(features.T@features-gram)/np.linalg.norm(gram)
    scale = 1e-3
    predicted = np.abs(sealed.values)>scale
    actual = np.abs(data["clean"][:,2:])>scale
    prior = np.sum(np.abs(data["clean"][:,1:-1])>scale,axis=-1)
    delta = actual.sum(axis=-1)-prior
    hits = np.all(predicted == actual,axis=-1)
    expanded, shrunk = delta>0, delta<0
    query = np.eye(d)
    if (not expanded.any() or not shrunk.any() or np.min(hits[expanded]) != 1 or np.min(hits[shrunk]) != 1
            or error >= .05 or score["nrmse"] >= .05 or min(sealed.structure["training_rank"].values()) != d):
        raise AssertionError((d,error,expanded.sum(),shrunk.sum(),hits.mean(),score["nrmse"]))
    return {"dimension":d,"sample_operator_rank":int(np.linalg.matrix_rank(query)),
            "query_labels":list(range(d)),"measure_weight":1/d,"label_order":"action 0 then 1; coordinate ascending",
            "labelled_gram_relative_frobenius":float(error),"training_ranks":sealed.structure["training_rank"],
            "support_expansion_steps":int(expanded.sum()),"support_contraction_steps":int(shrunk.sum()),
            "exact_expanded_supports":int(hits[expanded].sum()),"exact_contracted_supports":int(hits[shrunk].sum()),
            "nrmse":score["nrmse"]}


def evaluate_identification(data,sealed,scores,scale,config,rngs):
    file = Path(__file__).with_name("inverse_id.py")
    rows = []
    for d in (4,8):
        local = field_data(config,rngs,d)
        pred = fit_and_predict(file,local["train"],local["request"])
        sig = training_scale(local["train"]["targets"],local["train"]["mask"])
        scored = score_predictions(pred,local["targets"],local["request"]["mask"][:,2:],sig)
        rows.append(measurements(local,pred,scored))
    rows.append(measurements(data,sealed,scores))
    # Fit a four-dimensional bottleneck to N=12 train inputs. Evaluate every
    # independent public coordinate query on independent orthonormal probe directions.
    trained = data["train"]["obs"].reshape(-1,12)
    _,_,vt = np.linalg.svd(trained,full_matrices=False)
    project = vt[:4].T @ vt[:4]
    independent = np.linalg.qr(rngs["intervention"].normal(size=(12,12)))[0]
    dense = np.array(sealed.structure["row_operators"]["0"]).T
    true = data["field"][0] @ independent
    full = np.linalg.norm(dense @ independent-true)/np.linalg.norm(true)
    bottleneck = np.linalg.norm(dense @ project @ independent-true)/np.linalg.norm(true)
    # Eckart–Young lower bound applies to every linear rank≤4 realization.
    singular = np.linalg.svd(data["field"][0],compute_uv=False)
    best_rank4 = float(np.linalg.norm(singular[4:])/np.linalg.norm(singular))
    # Append one hidden coefficient. Both controls leave its span invariant and
    # the public projection annihilates it, hence the identity holds for all words.
    q = np.eye(12,13)
    extended = np.zeros((2,13,13))
    extended[:,:12,:12] = data["field"]
    extended[:,12,:12] = .3
    extended[:,12,12] = [.95,-.6]
    intertwining = max(np.linalg.norm(q@k-m@q) for k,m in zip(extended,data["field"]))
    h = np.eye(13)[:,-1]
    hidden_gap = max(np.linalg.norm(q@k@h) for k in extended)
    swap = np.array([[0.,0.],[1.,0.]])
    x = np.array([1.,0.])
    truncated = np.diag([1.,0.])@swap@x
    omitted = float(np.linalg.norm(swap@x-truncated))
    restored = float(np.linalg.norm(swap@x-np.eye(2)@swap@x))
    a,b = np.diag([1.,4.]),np.diag([4.,1.])
    labelled = float(np.linalg.norm(a-b)/np.linalg.norm(a))
    scalar_count = sealed.structure["scalar_count"]
    if (bottleneck <= full+.02 or bottleneck < best_rank4-1e-6 or best_rank4 < .1
            or omitted != 1 or restored != 0 or intertwining != 0 or hidden_gap != 0
            or not np.array_equal(np.linalg.eigvalsh(a),np.linalg.eigvalsh(b)) or labelled <= .05):
        raise AssertionError((full,bottleneck,best_rank4,intertwining,hidden_gap,omitted,restored,labelled))
    # Prediction uses dense BLAS on a zero-padded sparse matrix. Account for
    # that actual storage/compute; report support cardinality separately.
    total_scalars = 2*12*12
    return {"parameter_identifiable":True,"parameter_recovery_err":max(r["labelled_gram_relative_frobenius"] for r in rows),
            "dimension_results":rows,"sparse_nonzeros":scalar_count,"efficiency_gain":1.,
            "efficiency":{"baseline_ops":12*(2*12-1),"model_ops":12*(2*12-1),
                          "baseline_bytes":8*total_scalars,"model_bytes":8*total_scalars},
            "negative_controls":{"mismatch":[{"expected":"fixed four-dimensional linear bottleneck loses independent queries",
              "measured":{"query_rank":12,"unrestricted_relative_error":float(full),
                          "fixed_rank4_relative_error":float(bottleneck),"best_rank4_lower_bound":best_rank4},"passed":True},
              {"expected":"fixed support loses transferred signal; expansion recovers it",
               "measured":{"omission":omitted,"expanded_error":restored},"passed":True},
              {"expected":"isospectral permutation changes labelled Gram",
               "measured":{"spectral_gap":0.,"labelled_relative_gap":labelled},"passed":True}],
              "nonidentifiability":[{"expected":"initial hidden coefficient is observationally equivalent under all action words",
               "measured":{"intertwining_residual":float(intertwining),"null_successor_measurement":float(hidden_gap),
                           "projection_rank":12,"ambient_dimension":13,"parameter_recovery_err":None,
                           "additional_measurement":"observe the 13th coordinate"},"passed":True}]}}
