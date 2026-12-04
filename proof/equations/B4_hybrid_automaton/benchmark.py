"""Private, forcing-aware hybrid trajectories; evaluation never enters the fitted worker."""

from pathlib import Path
import numpy as np

from benchmark_views import supervised_view, rollout_view
from blind_evaluator import fit_and_predict, paired_gap

THRESHOLD = .037
SLOPES = np.array([[.32, .48], [.25, .20]])
OFFSETS = np.array([[-.55, .55], [.55, -.55]])


def update(x, op):
    side = (x >= THRESHOLD).astype(int)
    return SLOPES[op, side]*x + OFFSETS[op, side]


def generate_benchmark_dataset(config, rngs):
    groups, data = {}, {}
    length = config["public_view"]["horizon"] + config["public_view"]["prefix"] - 1
    noise = config["noise"]["low_uniform_halfwidth"]
    for name in ("train", "calibration", "test"):
        rng = rngs[name]
        n = config["splits"][name]
        ops = rng.integers(2, size=(n, length))
        if name != "test":
            # Do not expose the alternating control word during fit or calibration.
            alternates = np.all(ops[:,1:] != ops[:,:-1], axis=1)
            ops[alternates,1] = ops[alternates,0]
        else:
            ops[:n//2] = np.arange(length)%2
        # The public action names the active rule after a prospective toggle.
        # A second bit records the revision event itself. A revision preserves
        # the checkpoint, takes priority, and persists until the next toggle.
        previous_rule = np.column_stack((np.zeros(n,dtype=int),ops[:,:-1]))
        toggles = np.bitwise_xor(ops,previous_rule)
        control = np.stack((ops,toggles),axis=-1)
        rule = np.zeros(n,dtype=int)
        x = rng.uniform(-1, 1, n)
        measurements = [x.copy()]  # exact intervention position at time zero
        for active,toggle in zip(ops.T,toggles.T):
            rule = np.bitwise_xor(rule,toggle)
            assert np.array_equal(rule,active)
            x = update(x, rule)
            measurements.append(x + rng.uniform(-noise, noise, n))
        states = np.stack(measurements, axis=1)[..., None]
        groups[name] = [f'{config["seed"]}-{name}-{i}' for i in range(n)]
        if name == "test":
            data["request"], data["targets"] = rollout_view(states, control, config["public_view"]["prefix"])
            data["test_revisions"] = int(toggles.sum())
        else:
            data[name] = supervised_view(states, control)
    return {**data, "world_ids":groups}


def single_arm_prediction(train, request):
    x = train["obs"].reshape(-1,1)
    design = np.column_stack((x,np.ones(len(x))))
    labels = train["targets"].reshape(-1,1)
    actions = train["ops"][...,0].ravel()
    weights = {k: np.linalg.lstsq(design[actions==k],labels[actions==k],rcond=None)[0]
               for k in np.unique(actions)}
    current = request["obs"][:,-1,0]
    estimates = []
    for op in request["ops"][:, request["obs"].shape[1]:,0].T:
        features = np.column_stack((current,np.ones(len(op))))
        current = np.array([features[i] @ weights[k][:,0] for i,k in enumerate(op)])
        estimates.append(current)
    return np.stack(estimates,axis=1)[...,None]


def calibrated_bracket(cal, noise):
    # Active validation sweep on the fixed common scale. Both sample positions
    # are exactly imposed. Output errors are bounded independently by noise.
    x = np.linspace(-.25, .25, 65)
    y = update(x, np.zeros(len(x), dtype=int)) + cal.uniform(-noise,noise,len(x))
    gap = abs(np.diff(y))
    widths = np.diff(x)
    found = np.flatnonzero(gap > .5*widths + 2*noise)
    assert len(found) == 1
    i = found[0]
    return x[i:i+2].tolist(), float(gap[i]), float(.5*widths[i]+2*noise)


def smooth_control(rng, noise):
    # Centered laboratory fixture with known imposed offsets; fixed slope cap beta.
    beta = 400.
    separation = .2*.5**np.arange(12)
    result = []
    for h in separation:
        x = np.array([-h,h])
        hard = .75*x + (x>=0)
        smooth = .75*x + 1/(1+np.exp(-beta*x))
        observed = hard + rng.uniform(-noise, noise, 2)
        compatible = [name for name, fit in (("hard",hard),("sigmoid_400",smooth))
                      if np.max(abs(fit-observed)) <= noise]
        result.append(dict(gap=float(2*h), noisy_contrast=float(observed[1]-observed[0]),
                           hard_contrast=float(np.diff(hard)[0]), smooth_contrast=float(np.diff(smooth)[0]),
                           compatible=compatible))
    assert result[0]["compatible"] == ["hard","sigmoid_400"] and result[-1]["compatible"] == ["hard"]
    return result


def evaluate_identification(data, sealed, scores, scale, config, rngs):
    noise = config["noise"]["low_uniform_halfwidth"]
    bracket, jump, bound = calibrated_bracket(rngs["calibration"], noise)
    estimated = sealed.structure["threshold"]
    err = abs(estimated-THRESHOLD)
    assert bracket[0] < THRESHOLD <= bracket[1] and err < .05
    estimated_bracket = sealed.structure["adjacent_training_inputs"]
    assert estimated_bracket[0] < THRESHOLD <= estimated_bracket[1]
    coef = sealed.structure["coefficients"]
    coeff_errors = [np.max(abs(np.array(coef[str(float(a))])[:,:,0] -
                              np.column_stack((SLOPES[a],OFFSETS[a])))) for a in (0,1)]
    assert max(coeff_errors) < .01
    pred = single_arm_prediction(data["train"], data["request"])
    loss = np.mean(((pred-data["targets"])/scale)**2, axis=(1,2))
    ci = paired_gap(scores["trajectory_mse"], loss, data["world_ids"]["test"])
    assert ci[0] > config["statistics"]["separation"]
    smooth = smooth_control(rngs["intervention"], noise)
    # Negative-only forced trajectories fit exactly the same left map at both thresholds.
    start = rngs["intervention"].uniform(-1,-.1,64)
    trajectory = [start]
    for _ in range(9):
        trajectory.append(.32*trajectory[-1]-.55)
    states = np.stack(trajectory,axis=1)[...,None]
    ops = np.zeros((64,9))
    limited = supervised_view(states,ops)
    req,_ = rollout_view(states,ops,2)
    low = fit_and_predict(Path(__file__).with_name("inverse_id.py"),limited,req)
    assert not low.structure["guard_supported"]
    candidates = [.05,.6]
    fits = [np.where(states[:,:-1] < threshold, .32*states[:,:-1]-.55, .48*states[:,:-1]+.55)
            for threshold in candidates]
    assert all(np.array_equal(fit, states[:,1:]) for fit in fits)
    assert (.3 < candidates[0]) != (.3 < candidates[1])
    h = config["public_view"]["horizon"]
    return dict(parameter_recovery_err=err,parameter_identifiable=True,
                empirical_bracket=estimated_bracket,certified_calibration_bracket=bracket, measured_jump=jump,
                within_side_bound=bound,threshold_truth=THRESHOLD, affine_arm_max_errors=list(map(float,coeff_errors)),
                smooth_guard=dict(beta=400,noise_bound=noise,levels=smooth,coarse_verdict="inconclusive"),
                prefix=2,heldout_alternating_worlds=len(pred)//2,prospective_rule_toggles=data["test_revisions"],
                efficiency=dict(baseline_ops=6*h,model_ops=3*h,baseline_bytes=8,model_bytes=8),
                efficiency_gain=.5,
                negative_controls={
                    "mismatch":[dict(expected="single affine arm exceeds paired margin",measured=list(ci),passed=True)],
                    "nonidentifiability":[dict(expected="unvisited guard remains unresolved",
                        measured=dict(compatible_thresholds=candidates, observed_split=low.structure["guard_supported"],
                                      extra_probe=.3),passed=True),
                        dict(expected="coarse observations fit hard and steep sigmoid",
                             measured=smooth[0]["compatible"],passed=True)]})
