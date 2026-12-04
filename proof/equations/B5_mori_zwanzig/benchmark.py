"""Projected, reset two-dimensional dynamics and independent hidden-state controls."""

from pathlib import Path
import numpy as np

from benchmark_views import rollout_view, supervised_view
from blind_evaluator import fit_and_predict, paired_gap


NOW, MEMORY = .52, -.52


def generate_benchmark_dataset(config, rngs):
    # T=[[NOW,MEMORY],[1,0]], P=diag(1,0). Qh0=0, K0=MEMORY, Kj=0 (j>=1).
    data, ids = {}, {}
    steps = config["public_view"]["prefix"] + config["public_view"]["horizon"] - 1
    noise = config["noise"]["low_uniform_halfwidth"]
    for split in ("train","calibration","test"):
        rng, n = rngs[split], config["splits"][split]
        current = rng.uniform(-1,1,n)
        older = np.zeros(n)
        observations = []
        for _ in range(steps+1):
            observations.append(current + rng.uniform(-noise,noise,n))
            older,current = current,NOW*current+MEMORY*older
        states = np.stack(observations,axis=1)[...,None]
        ops = np.zeros((n,steps),dtype=int)
        ids[split] = [f'{config["seed"]}-{split}-{i}' for i in range(n)]
        if split == "test":
            data["request"],data["targets"] = rollout_view(states,ops,config["public_view"]["prefix"])
        else:
            data[split] = supervised_view(states,ops)
    return {**data,"world_ids":ids}


def memoryless(train,request):
    x = train["obs"].ravel()
    coeff = np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),train["targets"].ravel(),rcond=None)[0]
    state = request["obs"][:,-1,0]
    predictions = []
    for _ in range(request["ops"].shape[1] - request["obs"].shape[1]):
        state = coeff[0]*state + coeff[1]
        predictions.append(state)
    return np.stack(predictions,axis=1)[...,None]


def missing_initial_state(rng,candidate):
    # P sees x only, T(x,y)=(y,0.6y). QTP=0 for the entire family.
    rate = .6
    def projection(x,y):
        series = [x]
        for _ in range(9):
            x,y = y,rate*y
            series.append(x)
        return np.stack(series,axis=1)[...,None]
    x,y = rng.uniform(-1,1,(2,128))
    train = supervised_view(projection(x,y), np.zeros((128,9)))
    states = projection(np.zeros(2),np.array([-1.,1.]))
    request,truth = rollout_view(states,np.zeros((2,9)),1)
    sealed = fit_and_predict(candidate,train,request)
    assert sealed.uncertainty_reason and np.array_equal(sealed.values[0],sealed.values[1])
    observed = truth[:,0,0]
    # Since both requests coincide, every point prediction has loss >= diameter/2.
    lower = float(np.ptp(observed)/2)
    worst = float(np.max(abs(sealed.values[:,0,0]-observed)))
    assert lower == 1 and worst >= lower
    return dict(public_prefix=[0],possible_successors=sorted(observed.tolist()),minimax_error=lower,
                shared_prediction=float(sealed.values[0,0,0]),observed_worst_abs_error=worst,
                verdict="inconclusive",reason=sealed.uncertainty_reason,
                extra_observation="reveal y0 or an informative preparation history")


def evaluate_identification(data,sealed,scores,scale,config,rngs):
    structure = sealed.structure
    weights = np.asarray(structure["coefficients"]["0.0"])[:,0]
    measured = np.r_[weights[1],np.zeros(7)]
    reference = np.r_[MEMORY,np.zeros(7)]
    relative = float(np.linalg.norm(measured-reference)/np.linalg.norm(reference))
    assert structure["full_column_rank"] and relative < .05
    assert abs(weights[0]-NOW) < .01
    pred = memoryless(data["train"],data["request"])
    loss = np.mean(((pred-data["targets"])/scale)**2,axis=(1,2))
    ci = paired_gap(scores["trajectory_mse"],loss,data["world_ids"]["test"])
    assert ci[0] > config["statistics"]["separation"]
    candidate = Path(__file__).with_name("inverse_id.py")
    hidden = missing_initial_state(rngs["intervention"],candidate)
    # All-zero controls and readouts: every linear kernel (including +/-0.52) fits.
    states = np.zeros((32,10,1))
    ops = np.zeros((32,9))
    zeros = supervised_view(states,ops)
    req, truth = rollout_view(states,ops,2)
    low_rank = fit_and_predict(candidate,zeros,req)
    assert not low_rank.structure["full_column_rank"] and np.array_equal(low_rank.values,truth)
    witnesses = [-.52,.52]
    assert all(np.array_equal(k*states[:,:-2]+NOW*states[:,1:-1],states[:,2:]) for k in witnesses)
    # Private dev set: measurement innovation is bounded by sigma*(1+|a|+|k|).
    dev = data["calibration"]
    innovations = dev["targets"][:,1:] - NOW*dev["obs"][:,1:] - MEMORY*dev["obs"][:,:-1]
    max_res = float(np.max(abs(innovations)))
    noise_bound = config["noise"]["low_uniform_halfwidth"]*(1+abs(NOW)+abs(MEMORY))
    assert max_res <= noise_bound
    horizon = config["public_view"]["horizon"]
    # Compare a dense direct-history dot (including its zero tail), and the two-lag dot.
    baseline_ops = sum(2*t+1 for t in range(2,horizon+2))
    model_ops = 5*horizon
    return dict(parameter_identifiable=True, parameter_recovery_err=relative,lag_window=8,
                recovered_kernel=measured.tolist(),reference_kernel=reference.tolist(),
                projected_markov=weights[0],first_kernel=weights[1],true_tail_bound=0.,
                initialization=dict(public_prefix=2,hidden_reset=0,measurement_sigma=config["noise"]["low_uniform_halfwidth"]),
                residual=dict(initial_term_max=0.,measured_dev_max=max_res,measurement_bound=noise_bound),
                efficiency=dict(baseline_ops=baseline_ops,model_ops=model_ops,
                                baseline_bytes=8*(horizon+1),model_bytes=16),
                efficiency_gain=1-model_ops/baseline_ops,
                negative_controls={
                  "mismatch":[dict(expected="memoryless fit exceeds paired margin",measured=list(ci),passed=True)],
                  "nonidentifiability":[dict(expected="zero kernel, unresolved initial coordinate",measured=hidden,passed=True),
                     dict(expected="unexcited trajectories fit opposite kernels; design rank deficient",
                          measured=dict(compatible_k0=witnesses,ranks=low_rank.structure["design_rank"],
                                        verdict="inconclusive"),passed=True)]})
