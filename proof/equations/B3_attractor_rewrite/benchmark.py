"""Private eight-entity interventions for sparse binary rewriting."""
from itertools import product
from pathlib import Path

import numpy as np

from benchmark_views import rollout_view, supervised_view
from blind_evaluator import fit_and_predict


def transition(x, u):
    out = x.copy()
    row0, row1 = u == 0, u == 1
    out[row0,3] = np.sum(x[row0,:3],axis=1) % 2
    out[row1,5] = x[row1,4] ^ x[row1,5]
    return out


def generate_benchmark_dataset(config,rngs):
    worlds, data = {}, {}
    noise = config["noise"]["low_uniform_halfwidth"]
    for split in ("train","calibration","test"):
        rng = rngs[split]
        n = config["splits"][split]
        if split == "train":
            initial = np.asarray(list(product((0,1),repeat=8)))[rng.permutation(256)]
            # Paired actions from every reset; both interventions belong to the same world.
            initial = np.repeat(initial,2,axis=0)
            ids = np.repeat(np.arange(n),2)
        else:
            initial = rng.integers(2,size=(n,8))
            ids = np.arange(n)
        length = config["public_view"]["prefix"]+config["public_view"]["horizon"]
        u = rng.integers(2,size=(len(ids),length-1))
        if split == "train":
            u[:,0] = np.arange(len(ids)) % 2
            u[:,2] = u[:,1]  # reserve alternating operation strings for test
        elif split == "test":
            u[::2] = np.arange(length-1) % 2
        states = [initial]
        for action in u.T:
            states.append(transition(states[-1],action))
        latent = np.stack(states,axis=1)
        x = 2.*latent-1+rng.uniform(-noise,noise,latent.shape)
        worlds[split] = [f"{config['seed']}/{split}/{i}" for i in ids]
        if split == "test":
            data["request"],data["targets"] = rollout_view(x,u,config["public_view"]["prefix"])
        else:
            data[split] = supervised_view(x,u)
    return {**data, "world_ids":worlds,
            "fixed_ranges":{j:config["normalization"]["constant_or_categorical_range"] for j in range(8)}}


def f1(found, true):
    return 2*len(found & true)/(len(found)+len(true)) if found or true else 1.


def evaluate_identification(data, sealed, scored, scale, config, rngs):
    rules = sealed.structure["rules"]
    actual_writes = {(int(a),j) for a,r in rules.items() for j in r["writes"]}
    actual_reads = {(int(a),i,j) for a,r in rules.items() for i,j in r["read_edges"]}
    wf = f1(actual_writes,{(0,3),(1,5)})
    rf = f1(actual_reads,{(0,0,3),(0,1,3),(0,2,3),(1,4,5),(1,5,5)})
    assert wf == rf == 1 and all(r["support_status"] == "identified" for r in rules.values())
    low, high = np.array(sealed.structure["code_low"]),np.array(sealed.structure["code_high"])
    code_error = float(max(np.max(abs(low+1)),np.max(abs(high-1))))
    assert code_error < .05

    # A complete matched reset with the trigger held low fits identity and a conditional flip.
    grid = np.array(list(product((0,1),repeat=8)))
    absent = grid[grid[:,0] == 0]
    def probe(x):
        y = x.copy()
        y[:,1] ^= x[:,0]
        return np.stack([x,y],axis=1).astype(float)
    def fit_grid(x):
        states = probe(x)
        u = np.zeros((len(states),1))
        view = supervised_view(states,u)
        req,_ = rollout_view(states,u,1)
        return fit_and_predict(Path(__file__).with_name("inverse_id.py"),view,req)
    partial = fit_grid(absent).structure["rules"]["0"]
    recovered = fit_grid(grid).structure["rules"]["0"]
    assert partial["support_status"] == "lower_bound" and partial["writes"] == []
    assert recovered["support_status"] == "identified" and [0,1] in recovered["read_edges"]
    assert (probe(absent)[:,0] == probe(absent)[:,1]).all()
    # Correlated bits can substitute for one another in a fitted table. Neither
    # is a witnessed read without a reset that varies just that bit.
    linked = grid[grid[:,0] == grid[:,1]]
    after = linked.copy()
    after[:,3] = linked[:,1]
    pair = np.stack([linked,after],axis=1).astype(float)
    controls = np.zeros((len(pair),1))
    public, _ = rollout_view(pair,controls,1)
    proxy = fit_and_predict(Path(__file__).with_name("inverse_id.py"),supervised_view(pair,controls),public)
    pr = proxy.structure["rules"]["0"]
    assert pr["joint_reads"] in ([0],[1]) and pr["read_edges"] == [] and pr["support_status"] == "lower_bound"

    # A dense simultaneous complement changes all eight independent entities.
    # A member writing at most two must copy at least six of those coordinates.
    rng = rngs["intervention"]
    x = rng.integers(2,size=(128,8)).astype(float)
    dense_states = np.stack([x,1-x],axis=1)
    u = np.zeros((len(x),1))
    req, truth = rollout_view(dense_states,u,1)
    dense = fit_and_predict(Path(__file__).with_name("inverse_id.py"),supervised_view(dense_states,u),req)
    dense_error = float(np.sqrt(np.mean((dense.values-truth)**2)))
    assert dense_error >= np.sqrt(6/8)-1e-12
    # Count table cells in a generic uncompressed truth table and fitted local tables.
    dense_cells = len(rules)*256*8
    local_cells = sum(len(r["writes"])*2**len(r["joint_reads"]) for r in rules.values())
    dense_ops = 8+8+8  # encode full state, read row, materialize all 8 outputs
    local_ops = max(2*len(r["joint_reads"])+2*len(r["writes"]) for r in rules.values())
    return {"parameter_recovery_err":code_error, "parameter_identifiable":True,
            "write_f1":wf, "semantic_read_f1":rf, "input_coverage":{a:r["covered_inputs"]/256 for a,r in rules.items()},
            "unknown_edges_at_full_coverage":[], "efficiency_gain":1-local_ops/dense_ops,
            "efficiency":{"baseline_ops":dense_ops,"model_ops":local_ops,
                          "baseline_bytes":dense_cells,"model_bytes":local_cells+16*8},
            "negative_controls":{
                "nonidentifiability":[{"expected":"missing-trigger leaves the write/edge unresolved; a paired trigger reveals both",
                                       "measured":{"partial":partial,"after_intervention":recovered},"passed":True},
                                      {"expected":"correlated proxies give no single-coordinate witness",
                                       "measured":pr,"passed":True}],
                "mismatch":[{"expected":"two-write model misses at least six dense complements",
                             "measured":dense_error,"passed":True}]}}
