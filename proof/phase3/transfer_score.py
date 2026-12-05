"""Offline scoring of fixed-network transfer probes; no model transition is imported."""
import numpy as np
from scipy.stats import t

from models.evidence import Reader, TAIL, exact_count, root_ci, world_mse


def summarize(x, kind):
    if kind == "rate":
        v = exact_count(x)
        return [v["success"]/v["n"], *v["ci"]]
    if kind == "f1" and np.all(x == 1):
        # P(F1=1) lower-bounds the expected bounded score, including on new worlds.
        return [1., exact_count(x == 1)["ci"][0], 1.]
    if kind == "root":
        return root_ci(x)
    width = t.isf(TAIL, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    return [x.mean().item(), float(x.mean()-width), float(x.mean()+width)]


def for_fit(forecast, measured, mode, seed):
    tag = f"{mode}/{seed}/"
    f = lambda key: forecast[tag+key]
    y = lambda key: measured[tag+key]
    real, pred = y("b")-y("a"), f("b")-f("a")
    scale = f("scale")
    endpoints = {}
    def add(name, values, kind, side, cutoff):
        x = np.asarray(values)
        if x.ndim != 1 or len(x) != len(real) or not np.isfinite(x).all():
            raise ValueError(f"invalid independent-world vector {mode}/{name}")
        endpoints[name] = (x,kind,side,cutoff)
    add("response_nrmse",world_mse(pred,real,scale),"root","upper",.05)
    # Within-world action, time and coordinate differences contribute to the
    # support of a nonconstant forecast. A constant forecast yields exactly zero.
    add("nonconstant_forecast",np.var(pred.reshape(len(pred),-1), axis=1),"mean","lower",0.)
    details = {"worlds":len(real),"nonfinite_or_uncovered":0,"coordinate_scale":scale.tolist()}
    if mode == "B1":
        plus = y("vw")-y("a")
        add("superposition_rms",world_mse(plus,real+y("w")-y("a"),scale),"root","upper",.01)
        add("base_dependence_rms",world_mse(y("yv")-y("y"),real,scale),"root","upper",.01)
        pq, qp = y("pq1")[:,1]-y("pq0")[:,1], y("qp1")[:,1]-y("qp0")[:,1]
        add("order_effect_rms",world_mse(pq,qp,1.),"root","lower",.02)
    elif mode == "B2":
        divisor = 2*f("dose").item()
        ir, predicted_ir = real/divisor,pred/divisor
        add("labelled_pulse_nrmse",world_mse(predicted_ir,ir,scale),"root","upper",.05)
        a, b = abs(predicted_ir)>.001, abs(ir)>.001
        support = 2*(a&b).sum(axis=(1,2))/(a.sum(axis=(1,2))+b.sum(axis=(1,2)))
        add("labelled_support_f1",support,"f1","lower",.95)
        s5 = np.linalg.svd(y("rank_operator"),compute_uv=False)[:,4]
        # Each pair of sensor errors bounded by sigma contributes sigma/eta
        # to an entry; the matrix spectral error is at most N times that bound.
        bound = ir.shape[-1] * f("noise").item()/f("dose").item()
        add("rank5_minus_noise",s5-bound,"mean","lower",0.)
        details.update(size=ir.shape[-1],max_operator_noise=bound,
                       worst_world_rank5_margin=float(s5.min()-bound),
                       site_counts=np.bincount(f("site"),minlength=ir.shape[-1]).tolist())
    elif mode == "B3":
        interaction = y("c11")[:,0,2]-y("b")[:,0,2]-y("c01")[:,0,2]+y("a")[:,0,2]
        add("interaction_abs",abs(interaction),"mean","lower",.0004)
        exact, changed = np.ones(len(real),bool), np.zeros(len(real),bool)
        for k in ("a","b","c01","c11"):
            exact &= (f(k)==y(k)).all(axis=(1,2))
            changed |= np.any(y(k)[:,:,[0,1,3]]!=f(k+"_reset")[:,None,[0,1,3]],axis=(1,2))
        add("eight_step_exact",exact,"rate","lower",.95)
        add("nonwrite_changed",changed,"rate","upper",.01)
        details.update(factorial_cells=4, fixed_guard_coordinate=0, proposed_write=2)
    elif mode == "B4":
        widths = f("widths")
        details["widths_and_min_margins"] = []
        for k,(left,right) in enumerate((("left0","right0"),("left1","right1"),("a","b"))):
            margin = abs(y(right)[:,0,0]-y(left)[:,0,0]) - .5*widths[k] - 2*.0001
            details["widths_and_min_margins"].append([float(widths[k]),float(margin.min())])
        add("finest_guard_excess",margin,"mean","lower",0.)
        details.update(calibration_bracket=f("bracket").tolist(),
                       bracket_width=float(np.diff(f("bracket"))[0]))
    else:
        gain = real[:,:,0]/f("dose")[:,None]
        predicted = pred[:,:,0]/f("dose")[:,None]
        add("negative_lag_gain",-gain[:,0],"mean","lower",.05)
        add("kernel_nrmse",world_mse(predicted,gain,scale),"root","upper",.05)
        details["mean_signed_kernel"] = gain.mean(axis=0).tolist()
    return endpoints, details


def audit_data(forecast_file, answer_file, families, seeds):
    forecasts, outcomes = Reader(forecast_file), Reader(answer_file)
    results, statistics = {}, {}
    try:
        for mode in families:
            for seed in seeds:
                endpoints, details = for_fit(forecasts, outcomes, mode, seed)
                estimates = {}
                for name,(x, kind, side, cutoff) in endpoints.items():
                    values = summarize(x,kind)
                    passed = values[2]<cutoff if side == "upper" else values[1]>cutoff
                    estimates[name] = {"estimate":values[0],"simultaneous_ci":values[1:],
                                       "kind":kind,"side":side,"threshold":cutoff,"passed":bool(passed)}
                key = f"{mode}/{seed}"
                details["public_witness"] = all(v["passed"] for v in estimates.values())
                if mode == "B4":
                    details["public_witness"] &= details["bracket_width"]<.001
                details["endpoints"] = estimates
                results[key] = details
                statistics[key] = endpoints
    finally:
        forecasts.data.close()
        outcomes.data.close()
    return results, statistics
