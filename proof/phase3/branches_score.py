"""Offline scoring from sealed forecasts and an independently generated answer file."""
import numpy as np
from scipy.stats import beta, t


ALPHA = 0.05/4096


def world_mean(array):
    return np.asarray(array, float).reshape(len(array), -1).mean(axis=1)


def interval(values, *, root=False, binary=False):
    x = np.asarray(values, float)
    n = len(x)
    m = float(x.mean())
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite world endpoint")
    if binary:
        if not np.all((x == 0) | (x == 1)):
            raise ValueError("invalid Bernoulli endpoint")
        k = int(x.sum())
        lo = 0. if k == 0 else float(beta.ppf(ALPHA/2, k, n-k+1))
        hi = 1. if k == n else float(beta.ppf(1-ALPHA/2, k+1, n-k))
    else:
        half = 1.35*t.ppf(1-ALPHA/2, n-1)*x.std(ddof=1)/np.sqrt(n)
        lo, hi = m-half, m+half
    if root:
        lo, m, hi = np.sqrt(np.maximum([lo, m, hi], 0))
    return {"value": float(m), "ci": [float(lo), float(hi)], "worlds": n}


def root_contrast(x, y):
    # Paired delta-method influence of sqrt(mean(x)) - sqrt(mean(y)).
    left, right = np.sqrt(x.mean()), np.sqrt(y.mean())
    lx = (x-x.mean())/(2*left) if left > 0 else np.zeros_like(x)
    ly = (y-y.mean())/(2*right) if right > 0 else np.zeros_like(y)
    return interval(left-right+lx-ly)


def response(family, path):
    if family == "B4":
        return path[:, 1::2] - path[:, ::2]
    return path[:, 1:2] - path[:, :1]


def score(family, size, forecast, answers):
    ref = answers["truth"].astype(float)
    pred, summ = (forecast[k].astype(float) for k in ("public", "summary"))
    scale = forecast["scale"]
    obs = response(family, ref)
    def err(path):
        return world_mean(((response(family, path)-obs)/scale)**2)
    good, restricted = err(pred), err(summ)
    metrics = {"public_eight_step_response_nrmse": interval(good, root=True),
               "public_eight_step_absolute_nrmse": interval(world_mean(((pred-ref)/scale)**2), root=True),
               "summary_eight_step_response_nrmse": interval(restricted, root=True),
               "paired_summary_minus_public_response": root_contrast(restricted, good)}
    details = {"response_nrmse_by_horizon": np.sqrt(np.mean(((response(family, pred)-obs)/scale)**2,
                                                            axis=(0, 1, 3))).tolist()}
    if family == "B1":
        superpos = (ref[:, 3]-ref[:, 2]-ref[:, 1]+ref[:, 0])/scale
        base = ((ref[:, 5]-ref[:, 4])-(ref[:, 1]-ref[:, 0]))/scale
        order = (ref[:, 7, 1]-ref[:, 6, 1])/scale
        metrics.update(normalized_superposition_rms=interval(world_mean(superpos**2), root=True),
                       normalized_base_dependence_rms=interval(world_mean(base**2), root=True),
                       action_order_effect_rms=interval(world_mean(order**2), root=True),
                       wrong_basis_response_nrmse=interval(err(forecast["alternative"]), root=True))
    elif family == "B2":
        dose = forecast["dose"][:, None, None, None]
        pulse = obs/(2*dose)
        estimate = response(family, pred)/(2*dose)
        truth_support, predicted_support = np.abs(pulse)>0.001, np.abs(estimate)>0.001
        tp = world_mean(predicted_support & truth_support)
        support_size = world_mean(truth_support)+world_mean(predicted_support)
        f1 = np.divide(2*tp,support_size,out=np.ones_like(tp),where=support_size>0)
        above_noise = np.maximum(np.abs(pulse)-0.0001/dose,0)
        total = world_mean(above_noise)
        spill = np.divide(world_mean(np.where(predicted_support,0,above_noise)),total,
                          out=np.zeros_like(total),where=total>0)
        observed = answers["field_scan"].astype(float)
        fitted = forecast["scan"][forecast["boundary"]]
        gram = observed.transpose(0, 2, 1) @ observed/size
        fitted_gram = fitted.transpose(0, 2, 1) @ fitted/size
        gram_error = np.linalg.norm(fitted_gram-gram, axis=(1,2)) / np.linalg.norm(gram, axis=(1,2))
        singular = np.linalg.svd(observed, compute_uv=False)[:, 4] if size > 4 else None
        if singular is not None:
            noise_bound = size*0.0001/forecast["dose"]  # ||E||₂ ≤ size·max|Eij|
            metrics["rank_five_margin"] = interval(singular-noise_bound)
            details["worst_single_world_rank_margin"] = float(np.min(singular-noise_bound))
        support_result = {"value":float(f1.mean()),"ci":[interval(f1==1,binary=True)["ci"][0],1.],"worlds":len(f1)}
        spill_result = {"value":float(spill.mean()),"ci":[0.,interval(spill>0,binary=True)["ci"][1]],"worlds":len(spill)}
        metrics.update(labelled_pulse_response_nrmse=interval(world_mean(((pulse-estimate)/scale)**2), root=True),
                       support_f1=support_result, off_target_fraction=spill_result,
                       labelled_gram_relative_error=interval(gram_error),
                       permuted_label_response_nrmse=interval(err(forecast["alternative"]), root=True))
        if "dense" in forecast:
            details["free_dense_seen_size_response_nrmse"] = interval(err(forecast["dense"]), root=True)
        else:
            details["free_dense_seen_size_response_nrmse"] = None
        details["support_changes"] = {k:int(v) for k,v in zip(
            ("expansions","contractions"),[(np.diff(truth_support.sum(axis=3),axis=2)>0).sum(),
                                           (np.diff(truth_support.sum(axis=3),axis=2)<0).sum()])}
        details["worlds_below_pulse_noise_floor"] = int((total==0).sum())
        details["labelled_response_example"] = {
            "world_index": 0, "perturbed_position": int(forecast["pos"][0]),
            "action_word": forecast["ops"][0,0].tolist(),
            "forecast": estimate[0,0].round(5).tolist(), "observed": pulse[0,0].round(5).tolist()}
    elif family == "B3":
        correct = np.all(pred == ref, axis=(1,2,3))
        previous = np.concatenate([forecast["x"][:, :, None], ref[:, :, :-1]], axis=2)
        unchanged = np.where(forecast["ops"] == 0, 3, 4)
        nonwrite = np.arange(size) != unchanged[..., None]
        changed = np.any(nonwrite & (ref != previous), axis=(1,2,3))
        mixed = ref[:,3,0,3]-ref[:,2,0,3]-ref[:,1,0,3]+ref[:,0,0,3]
        metrics.update(exact_path_probability=interval(correct,binary=True),
                       nonwrite_change_probability=interval(changed,binary=True),
                       four_cell_mixed_difference_magnitude=interval(abs(mixed)),
                       full_truth_table_coverage=interval(answers["cube_covered"],binary=True))
        details["visible_trigger_patterns"] = int(np.unique(forecast["x"][:,:,:3].reshape(-1,3),axis=0).shape[0])
        details["excluded_by_fixed_side_interaction"] = ["B1","B2","B4","B5"]
    elif family == "B4":
        widths = forecast["x"][:,1::2,0]-forecast["x"][:,::2,0]
        m = abs(obs[:,:,0,0])-0.5*widths-2*0.0001
        metrics.update(hard_guard_net_margin_at_finest_bracket=interval(m[:,-1]),
                       kink_net_slope_difference=interval(answers["kink_margin"]),
                       bracket_width=interval(widths[:,-1]),
                       equal_arm_net_margin=interval(answers["equal_arm_margin"]),
                       bounded_slope_null_net_margin=interval(answers["bounded_margin"]))
        details["widths"] = widths[0].tolist()
        details["mean_absolute_jump_hard"] = np.abs(obs[:,:,0,0]).mean(axis=0).tolist()
        details["mean_absolute_jump_logistic_400"] = answers["smooth_gap"].mean(axis=0).tolist()
        details["smooth_kink_null_max_margin"] = float(answers["smooth_kink_margin"].max())
        details["threshold_in_all_finest_intervals"] = bool(answers["coverage"].all())
    else:
        dose = forecast["dose"]
        slope = obs[:,0,0,0]/(2*dose)
        kernel = (response(family, pred)-obs) / (2*dose[:,None,None,None])
        metrics.update(negative_lag_slope=interval(-slope),
                       response_kernel_rmse=interval(world_mean(kernel**2),root=True),
                       order_one_minus_order_two_response=root_contrast(err(forecast["alternative"]),good),
                       companion_difference=interval(answers["companion_clean_max"]),
                       zero_kernel_slope=interval(answers["zero_slope"]))
        details["measured_lag_response"] = (obs[:,0,:,0]/(2*dose[:,None])).mean(axis=0).tolist()
        details["same_history_hidden_init_worst_fork"] = float(np.max(answers["hidden_fork"]))
        details["time_displaced_response_nrmse"] = interval(err(forecast["wrong_time"]),root=True)
    return {"metrics":metrics, "details":details}
