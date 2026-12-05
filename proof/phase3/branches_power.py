"""Pre-confirmation paired power and extreme-tail pilot calibration for fixed worlds."""
from pathlib import Path
import numpy as np
from scipy.stats import beta, binom, t

from branches_run import CASES, HERE, SPEC, digest, read, write
from branches_score import ALPHA, response, world_mean


def add_contrast(out, name, left, right, rule, threshold):
    out.append((name, np.column_stack((left,right)), rule, threshold))


def pilot_design(directory):
    contrasts, means = [], []
    for i,(family,size) in enumerate(CASES):
        key = f"{i}_{family}_{size}"
        with np.load(directory/(key+"_forecast.npz")) as f, np.load(directory/(key+"_answers.npz")) as a:
            ref = response(family,a["truth"].astype(float))
            def mse(reader):
                return world_mean(((response(family,f[reader].astype(float))-ref)/f["scale"])**2)
            public = mse("public")
            add_contrast(contrasts,key+"/public_absolute_gate",public,public*0,"upper",0.05)
            if family in ("B1","B2","B5"):
                add_contrast(contrasts,key+"/wrong_candidate_gap",mse("alternative"),public,"lower",0.02)
                add_contrast(contrasts,key+"/summary_response_equivalence",mse("summary"),public,"equivalence",0.01)
            if family=="B3":
                add_contrast(contrasts,key+"/summary_gap",mse("summary"),public,"lower",0.02)
            if family=="B4":
                means.append(("B4/finest_guard_margin",abs(ref[:,-1,0,0])-0.5*0.00078125-0.0002,"lower",0.))
                means.append(("B4/kink_margin",a["kink_margin"],"lower",0.))
            if family=="B5":
                means.append(("B5/negative_lag", -ref[:,0,0,0]/(2*f["dose"]),"lower",0.05))
                means.append(("B5/zero_lag",a["zero_slope"],"equivalence",0.01))
            if family=="B1":
                path = a["truth"].astype(float)
                means.append(("B1/order_mse",world_mean(((path[:,7,1]-path[:,6,1])/f["scale"])**2),"lower",0.02**2))
            if family=="B2" and size in (12,16):
                mat = a["field_scan"].astype(float)
                margin = np.linalg.svd(mat,compute_uv=False)[:,4]-size*0.0001/f["dose"]
                means.append((key+"/rank_margin",margin,"lower",0.))
    return contrasts, means


def evaluate(rule, lower, upper, threshold):
    if rule=="upper":
        return upper<threshold
    if rule=="lower":
        return lower>threshold
    return (lower>-threshold)&(upper<threshold)


def binomial_gate(n):
    counts = np.arange(n+1)
    hi = np.ones(n+1)
    hi[:-1] = beta.ppf(1-ALPHA/2,counts[:-1]+1,n-counts[:-1])
    acceptable = counts[hi<=0.01]
    power = binom.cdf(acceptable[-1],n,0.0001)
    # Validate both equal-tailed endpoints of CP at small and central null probabilities.
    lo = 1-hi[::-1]
    supported = {}
    for p in (0.,0.0001,0.001,0.01,0.5,0.99,0.9999,1.):
        inside = (lo<=p)&(p<=hi)
        supported[str(p)] = float(binom.pmf(counts[inside],n,p).sum())
    return {"simultaneous_slot_alpha":ALPHA,"alternative_nonwrite_error":0.0001,
            "allowed_failure_count_at_error_gate":int(acceptable[-1]),"power_exact":float(power),
            "binomial_interval_coverage_at_p":supported,
            "interpretation":"Design alternatives, conditional on fixed model; 256 pilot worlds cannot establish a true error rate of 0.0001."}


def run():
    pilot = HERE/"branch_results"/"pilot"
    if read(pilot/"forecast_lock.json")["spec_sha256"]!=digest(SPEC):
        raise ValueError("pilot belongs to another protocol")
    contrasts, means = pilot_design(pilot)
    n = read(SPEC)["split"]["confirm_worlds"]
    rng = np.random.default_rng(770327)
    crit = 1.35*t.ppf(1-ALPHA/2,n-1)
    count = 20000
    # Each draw resamples intact pilot worlds. S/O/alternatives and interventions remain paired.
    batches = []
    for _,pair,_,_ in contrasts:
        x,y = pair.T
        batches.extend([x,y,x*x,y*y,x*y])
    for _,v,_,_ in means:
        batches.extend([v,v*v])
    moments = np.stack(batches,axis=1)
    names = [c[0] for c in contrasts]+[m[0] for m in means]
    passes = dict.fromkeys(names,0)
    joint = 0
    # Draw independent weight vectors for each case. Reuse a case's vector for all its targets.
    groups = []
    for case_id in range(len(CASES)):
        cols = []
        for j,(name,*_) in enumerate(contrasts):
            if name.startswith(str(case_id)+"_"):
                cols.extend(range(5*j,5*j+5))
        for j,(name,*_) in enumerate(means):
            fid = name.split("/")[0]
            if fid.startswith(str(case_id)+"_") or fid==CASES[case_id][0] and fid!="B2":
                cols.extend([5*len(contrasts)+2*j,5*len(contrasts)+2*j+1])
        groups.append(cols)
    probs = np.full(len(moments),1/len(moments))
    for _ in range(count//250):
        z = np.zeros((250,moments.shape[1]))
        for cols in groups:
            w = rng.multinomial(n,probs,size=250)
            z[:,cols] = (w@moments[:,cols])/n
        ok = np.ones(250,bool)
        for j,(name,_,rule,threshold) in enumerate(contrasts):
            x,y,xx,yy,xy = z[:,5*j:5*j+5].T
            rx,ry = np.sqrt(x),np.sqrt(y)
            sx = np.divide(1,2*rx,out=np.zeros_like(rx),where=rx>0)
            sy = np.divide(1,2*ry,out=np.zeros_like(ry),where=ry>0)
            var = sx*sx*(xx-x*x)+sy*sy*(yy-y*y)-2*sx*sy*(xy-x*y)
            half = crit*np.sqrt(np.maximum(var,0)/(n-1))
            passed = evaluate(rule,rx-ry-half,rx-ry+half,threshold)
            passes[name] += int(passed.sum())
            ok &= passed
        for j,(name,_,rule,threshold) in enumerate(means):
            mu,m2 = z[:,5*len(contrasts)+2*j:5*len(contrasts)+2*j+2].T
            half = crit*np.sqrt(np.maximum(m2-mu*mu,0)/(n-1))
            passed = evaluate(rule,mu-half,mu+half,threshold)
            passes[name] += int(passed.sum())
            ok &= passed
        joint += int(ok.sum())

    # Extreme-tail calibration of the continuous world means and paired influences.
    # Standardizing first avoids cancellation for nearly equal summary/public forecasts.
    checks = {}
    for name,pair,_,_ in contrasts:
        x,y = pair.T
        rx,ry = np.sqrt(x.mean()),np.sqrt(y.mean())
        left = (x-x.mean())/(2*rx) if rx else np.zeros_like(x)
        right = (y-y.mean())/(2*ry) if ry else np.zeros_like(y)
        checks[name] = left-right
    checks.update({name:v for name,v,_,_ in means})
    varying = {name:(v-v.mean())/v.std() for name,v in checks.items() if v.std()>1e-14}
    matrix = np.stack(list(varying.values()),axis=1)
    # columns can share simulation draws for marginal coverage estimation.
    mat = np.concatenate((matrix,matrix*matrix),axis=1)
    tail_reps = 400000
    failures = np.zeros(len(varying),int)
    for _ in range(tail_reps//1000):
        w = rng.multinomial(n,probs,size=1000)
        vals = (w@mat)/n
        m,m2 = np.split(vals,2,axis=1)
        hw = crit*np.sqrt(np.maximum(m2-m*m,0)/(n-1))
        failures += (abs(m)>hw).sum(axis=0)
    coverage = {key:{"misses":int(k),"marginal_miss_probability_upper95":float(beta.ppf(0.95,k+1,tail_reps-k))}
                for key,k in zip(varying,failures)}
    binary = binomial_gate(n)
    result = {"protocol_sha256":digest(SPEC),"pilot_forecast_lock_sha256":digest(pilot/"forecast_lock.json"),
              "split":"pilot only; no size-20 worlds generated","models":"one fixed fitted reader per family",
              "worlds_per_case":n,"power_repetitions":count,"tail_repetitions":tail_reps,
              "conditional_joint_continuous_power":joint/count,"power":{k:v/count for k,v in passes.items()},
              "binary_design":binary,"conservative_joint_design_power_lower":
                  max(0.,joint/count-(1-binary["power_exact"])*2),
              "paired_influence_tail_coverage":coverage,
              "coverage_scope":"Pilot empirical-law calibration for varying means and paired root influences, with per-endpoint Monte Carlo uncertainty. CP is exact independently of pilot. An untouched size has no empirical power estimate.",
              "untouched_size20_power":"unmeasured; evaluate its prespecified CI or report inconclusive"}
    write(pilot/"power.json",result)
    print("Joint continuous pilot power",joint/count,"; binary",binary["power_exact"],
          "; worst per-endpoint upper miss probability",max(d["marginal_miss_probability_upper95"] for d in coverage.values()))


if __name__=="__main__":
    run()
