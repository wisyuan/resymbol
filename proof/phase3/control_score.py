"""Independent world-level rescoring. No candidate is fitted or called here."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from control_model import BLOCKS, VIEWS, transcript_counts


def binomial(k, n, alpha):
    if not (0 <= k <= n and n > 0):
        raise ValueError("invalid number of independent successes")
    return [float(beta.ppf(alpha / 2, k, n - k + 1)) if k else 0.,
            float(beta.isf(alpha / 2, k + 1, n - k)) if k < n else 1.]


def loss_curve(cond, p):
    return np.sqrt(cond[0] + np.asarray(p) * (cond[1] - cond[0]))


def interval(cond, bounds):
    return sorted(map(float, loss_curve(cond, bounds)))


def gap_interval(cond, other, bounds):
    # Both roots depend on the same binomial prevalence. Equal functions cancel exactly.
    if np.array_equal(cond, other):
        return [0., 0.]
    lo, hi = interval(cond, bounds)
    full_lo, full_hi = interval(other, bounds)
    return [lo-full_hi, hi-full_lo]


def tv(kind, policy, view):
    if view == "S":
        return 0.0  # same fixed statistics and independently randomized future schedule
    a,b = [transcript_counts(kind, policy, bit, VIEWS[view]) for bit in (0,1)]
    return sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys() | b.keys()) / 32


def blind_score(directory, protocol):
    from phase3_io import digest, read, write
    cfg = protocol["information_controls"]
    manifest = read(directory/"manifest.json")
    for name, sha in manifest["files"].items():
        if digest(directory/name) != sha:
            raise ValueError(f"sealed artifact changed: {name}")
    if digest(directory/"forecasts.npz") != manifest["order"][0]["sha256"]:
        raise ValueError("private scoring does not refer to the prediction lock")
    alpha = protocol["global_familywise_alpha"] / protocol["bonferroni_capacity"]
    limits = protocol["thresholds"]
    output = {}
    with np.load(directory/"forecasts.npz") as forecasts, np.load(directory/"targets.npz") as targets:
        for case in sorted(targets.files):
            truth = targets[case]
            rule = np.max(truth[:,1], axis=1)
            n = len(rule)
            if truth.shape != (n, 2, 8) or n != cfg["worlds"][manifest["split"]] or len(np.unique(rule)) != 2:
                raise ValueError("invalid world or horizon coverage")
            prevalence = binomial(int(rule.sum()), n, alpha)
            draws = np.random.default_rng(7957).binomial(n, rule.mean(), size=4096)/n
            for policy in cfg["interventions"]:
                metrics, conditions = {}, {}
                for view in VIEWS:
                    key = f"{case}-{policy}-{view}"
                    pred = forecasts[key]
                    if pred.shape != truth.shape or not np.isfinite(pred).all():
                        raise ValueError(f"missing or invalid forecast: {key}")
                    # Subtract in real arithmetic even when the targets use uint8.
                    delta = pred[:,1]-pred[:,0] - (truth[:,1].astype(float)-truth[:,0])
                    error = (delta**2).mean(axis=1)  # categorical training range is one
                    cond = [float(error[rule==bit][0]) for bit in (0,1)]
                    if any(not np.allclose(error[rule==b], cond[b], atol=1e-14, rtol=0) for b in (0,1)):
                        raise ValueError("world loss is not on the precertified two-point support")
                    support = manifest["conditional_mse"][key]
                    if not np.allclose(cond, support, rtol=0, atol=1e-14):
                        raise ValueError("worlds violate exhaustive support certificate")
                    exact = int(np.all(np.isclose(pred, truth, atol=1e-12, rtol=0),axis=(1,2)).sum())
                    whole = binomial(exact,n,alpha)
                    ci = interval(cond, prevalence)
                    metrics[view] = {"response_nrmse":float(np.sqrt(error.mean())), "simultaneous_ci":ci,
                                     "exact_rollouts":exact, "whole_match_ci":whole, "missing":0,
                                     "semantic_bit_TV":manifest["transcript_tv"][key],
                                     "passes":bool(ci[1]<limits["absolute_response_rmse"] and whole[0]>=limits["exact_rollout_rate"])}
                    conditions[view] = cond
                full = conditions["F"]
                for view, m in metrics.items():
                    c = conditions[view]
                    m["paired_gain_vs_F"] = m["response_nrmse"]-metrics["F"]["response_nrmse"]
                    m["gain_ci"] = gap_interval(c, full, prevalence)
                    m["paired_bootstrap_se"] = float(np.std(loss_curve(c,draws)-loss_curve(full,draws),ddof=1))
                passing = [v for v in VIEWS if metrics[v]["passes"]]
                if "S" in passing:
                    minimal = ["S"]
                elif "O" in passing:
                    minimal = ["O"]
                else:
                    minimal = [v for v in passing if not any(set(VIEWS[w]) < set(VIEWS[v]) for w in passing)]
                full_only = passing == ["F"]
                proper = [metrics[v] for v in VIEWS if v != "F"]
                strict = full_only and all(m["semantic_bit_TV"] == 0 for m in proper) and metrics["F"]["semantic_bit_TV"]==1
                first = full_only and all(m["simultaneous_ci"][0]>limits["absolute_response_rmse"] and
                                          m["gain_ci"][0]>limits["separation"] for m in proper)
                verdict = ("full_necessary_in_registered_partition" if strict and first else
                           "first_success_among_tested_views" if first else "public_sufficient" if "O" in minimal or "S" in minimal
                           else "partial_sufficient" if minimal else "inconclusive_missing_excitation")
                output[f"{case}/{policy}"] = {"verdict":verdict, "worlds":n, "minimum_verified_views":minimal,
                                               "effects":metrics, "independent_fitted_models":0,
                                               "basis":"fixed synthetic measurement map and registered two-law family"}
    return output


def reveal(directory, anonymous, protocol):
    from phase3_io import digest, read
    key = read(directory/"source_reveal.json")
    if key["decision_lock"] != digest(directory/"decision_lock.json") or read(directory/"decision_lock.json") != anonymous:
        raise ValueError("private source mapping does not refer to locked decisions")
    if set(key["cases"].values()) != set(protocol["information_controls"]["challenges"]):
        raise ValueError("unexpected source mapping")
    output = {}
    for name,row in anonymous.items():
        case,policy = name.split("/")
        kind = key["cases"][case]
        for view, result in row["effects"].items():
            if result["semantic_bit_TV"] != tv(kind,policy,view):
                raise ValueError("independent finite-law replay disagrees with blind certificate")
        output[kind+"/"+policy] = row
    return output


def score(directory, protocol):
    return reveal(directory,blind_score(directory,protocol),protocol)
