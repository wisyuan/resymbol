"""Run and replay the preregistered public-state assays on NumPy micro-world simulators."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.stats import beta, binom, t

from phase3_io import HERE, check_release, digest, read, write
from models.evidence import Bundle, Reader
from transfer_score import audit_data

OUT = HERE/"transfer"
SPEC = read(HERE/"transfer_spec.json")
FAMILIES = ["B1", "B2", "B3", "B4", "B5"]
FITTERS = [4101, 4103]
CONFIG = read(HERE/"models"/"spec.json")
TAIL = .05/(2*4096)
SOURCES = ["transfer_run.py", "transfer_score.py", "transfer_assays.py", "transfer_spec.json",
           "models/micro_models.py"]


def model_settings():
    data = {section:CONFIG[section] for section in ("micro", "splits", "familywise")}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def checkpoints():
    from models.micro_models import fitted
    result = {}
    for mode in FAMILIES:
        for seed in FITTERS:
            net, _, _, scale, _ = fitted(mode,seed,CONFIG["micro"],CONFIG["splits"])
            result[mode,seed] = (net, scale)
    return result


def fingerprint(net):
    acc = hashlib.sha256()
    for arr in (net.hidden, net.bias, net.chart, *net.output):
        raw = np.ascontiguousarray(arr)
        acc.update(str((raw.shape, raw.dtype.str)).encode())
        acc.update(raw.tobytes())
    return acc.hexdigest()


def prospectively_registered():
    registry = read(HERE/"release.json")["locked"]
    if registry["proof/phase3/transfer_spec.json"] != digest(HERE/"transfer_spec.json"):
        raise ValueError("transfer specification differs from global design seal")
    return check_release()


def build_forecasts(split, out, nets):
    from models.micro_models import roll
    from transfer_assays import calibrate, reader, schedule
    result = Bundle()
    calibration = {}
    n = SPEC["worlds"][split]
    for (mode,seed),(net,scale) in nets.items():
        tag = f"{mode}/{seed}/"
        cal = np.random.default_rng([SPEC["seeds"]["calibration"], int(mode[1]), seed])
        fitted = calibrate(mode, net.forward, cal, SPEC["worlds"]["calibration"])
        calibration[tag.rstrip("/")] = {k:np.asarray(v).tolist() for k,v in fitted.items()}
        random = np.random.default_rng([SPEC["seeds"][split],int(mode[1]),seed])
        # The pilot uses size 12; the size-20 probe is opened only after the component seal.
        requests,meta = schedule(mode,random,n,fitted,12 if split=="pilot" else 20)
        result.add(tag+"scale",scale)
        for k in ("noise","bracket"):
            if k in fitted:
                result.add(tag+k,fitted[k])
        for k,v in meta.items():
            result.add(tag+k,v)
        for k,(x,u) in requests.items():
            result.add(tag+k+"_reset",x)
            result.add(tag+k+"_actions",u)
            result.add(tag+k,roll(mode,x,u,lambda state,a: reader(mode,fitted,state,a)))
    write(out/"calibration.json",calibration)
    predicted = result.save(out/"forecasts.npz")
    seal = {"stage":"forecasts_sealed_before_simulator_futures","split":split,
            "model_settings_sha256":model_settings(),"global_design":prospectively_registered(),
            "files":{"forecasts.npz":predicted,"calibration.json":digest(out/"calibration.json")},
            "checkpoint_sha256":{f"{mode}/{seed}":fingerprint(net) for (mode,seed),(net,_) in nets.items()}}
    if split=="test":
        seal["component_release"] = digest(OUT/"pilot"/"release.json")
    write(out/"forecast_lock.json",seal)


def collect(out,nets):
    from models.micro_models import roll
    from transfer_assays import field_operator
    observed = Bundle()
    prefix = Reader(out/"forecasts.npz")
    try:
        for (mode,seed),(net,_) in nets.items():
            tag = f"{mode}/{seed}/"
            for key in sorted(prefix.names):
                if key.startswith(tag) and key.endswith("_reset"):
                    k = key.removesuffix("_reset")
                    observed.add(k,roll(mode,prefix[key],prefix[k+"_actions"],net.forward))
            if mode=="B2":
                observed.add(tag+"rank_operator",field_operator(net.forward,prefix[tag+"base"],prefix[tag+"dose"].item(),0))
    finally:
        prefix.data.close()
    sha = observed.save(out/"responses.npz")
    write(out/"answer_lock.json",{"forecast_lock":digest(out/"forecast_lock.json"),"responses_sha256":sha})


def rescore(split,out):
    seal = read(out/"forecast_lock.json")
    answers = read(out/"answer_lock.json")
    if (seal["split"] != split or answers["forecast_lock"] != digest(out/"forecast_lock.json")
            or answers["responses_sha256"] != digest(out/"responses.npz")
            or any(digest(out/file)!=sha for file,sha in seal["files"].items())):
        raise ValueError("transfer archive seal mismatch")
    rows,statistics = audit_data(out/"forecasts.npz",out/"responses.npz",FAMILIES,FITTERS)
    if len(rows)!=10 or any(row["worlds"]!=SPEC["worlds"][split] for row in rows.values()):
        raise ValueError("missing worlds or missing simulator")
    count = sum(len(row["endpoints"]) for row in rows.values())
    if count>128:
        raise ValueError("interval allocation exceeded")
    return {"split":split,"worlds_per_fixed_fit":SPEC["worlds"][split],"independent_worlds":sum(
        row["worlds"] for row in rows.values()), "conditional_fixed_fits":len(rows),"interval_count":count,
        "familywise_alpha":.05,"global_divisor":4096,"forecast_seal_sha256":digest(out/"forecast_lock.json"),
        "rows":rows},statistics


def power(pilot):
    """Monte Carlo over whole pilot worlds for a fixed fit; bound binary alternatives separately."""
    rng = np.random.default_rng(SPEC["seeds"]["power"])
    n, nrep = SPEC["worlds"]["test"], 6000
    critical = t.isf(TAIL,n-1)
    joint = np.ones(nrep, bool)
    bin_failure = 0.
    detail = {}
    # Exact event cutoffs and power at explicitly separated binary alternatives.
    for label, prob, limit in (("success",.9999,.95),("failure",.0001,.01)):
        k = np.arange(n+1)
        if label=="success":
            lo = np.r_[0., beta.ppf(TAIL,k[1:],n-k[1:]+1)]
            acceptable = np.flatnonzero(lo>=limit)
            p = float(binom.sf(acceptable.min()-1,n,prob))
        else:
            hi = np.r_[beta.isf(TAIL,k[:-1]+1,n-k[:-1]),1.]
            acceptable = np.flatnonzero(hi<=limit)
            p = float(binom.cdf(acceptable.max(),n,prob))
        detail[label] = {"alternative_probability":prob,"joint_component_power":p}
        # Two B2 F1 gates require success, along with two B3 exact and two copy-error gates.
        bin_failure += (4 if label=="success" else 2)*(1-p)
    for series in pilot.values():
        width = len(next(iter(series.values()))[0])
        weights = rng.multinomial(n,np.ones(width)/width,size=nrep)
        for x, kind, side, limit in series.values():
            if kind=="rate" or kind=="f1" and np.all(x==1):
                continue
            x = x.astype(float)
            m = weights @ x/n
            v = np.maximum(0.,(weights @ (x*x)/n-m*m)*n/(n-1))
            bound = m + (1 if side=="upper" else -1)*critical*np.sqrt(v/n)
            if kind=="root":
                bound = np.sqrt(np.maximum(0.,bound))
            joint &= bound<limit if side=="upper" else bound>limit
    successes = int(joint.sum())
    lower = float(beta.ppf(.025,successes,nrep-successes+1)) if successes else 0.
    return {"split":"independent pilot, B2 uses size 12","resamples":nrep,"prospective_n":n,
            "paired_unit":"world, retaining all experiments within a fixed simulator",
            "continuous_joint_power":float(joint.mean()),"binary_alternatives":detail,
            "conservative_joint_lower":max(0.,lower-bin_failure),"target":.90,
            "extrapolation":"conditional on empirical pilot law for continuous endpoints and stated binary alternatives; size 20 has no pilot power estimate"}


def lock(nets):
    from models import evidence
    pilot = OUT/"pilot"
    sources = {name:digest(HERE/name) for name in SOURCES}
    shared = ("Bundle","Reader","digest","file_digest","exact_count","world_mse","root_ci")
    shared_hashes = {name:hashlib.sha256(inspect.getsource(getattr(evidence,name)).encode()).hexdigest()
                     for name in shared}
    artifact_names = ("forecast_lock.json", "answer_lock.json", "results.json", "power.json")
    entry = {"global_design_sha256":prospectively_registered(),"spec_sha256":digest(HERE/"transfer_spec.json"),
             "model_settings_sha256":model_settings(),"sources":sources,"shared_functions_sha256":shared_hashes,
             "pilot_files":{k:digest(pilot/k) for k in artifact_names},
             "checkpoint_sha256":{f"{k[0]}/{k[1]}":fingerprint(net) for k,(net,_) in nets.items()}}
    if entry["checkpoint_sha256"]!=read(pilot/"forecast_lock.json")["checkpoint_sha256"]:
        raise ValueError("fixed simulated weights differ from pilot")
    return entry


def run(stage):
    split = "pilot" if stage=="pilot" else "test"
    folder = OUT/("pilot" if split=="pilot" else "confirmation")
    if stage=="rescore":
        if rescore("test",folder)[0]!=read(folder/"results.json"):
            raise ValueError("independent scoring mismatch")
        print("Independent transfer rescoring passed for ten fixed NumPy fits")
        return
    nets = checkpoints()
    if stage=="seal":
        pilot = OUT/"pilot"
        entry = lock(nets)
        if (rescore("pilot",pilot)[0]!=read(pilot/"results.json") or
                read(pilot/"power.json")["conservative_joint_lower"] < .9):
            raise ValueError("pilot score or registered power gate failed")
        if (OUT/"confirmation"/"forecast_lock.json").exists():
            if read(pilot/"release.json")!=entry:
                raise ValueError("a confirmed component cannot be resealed")
        else:
            write(pilot/"release.json",entry)
        print("component release",digest(pilot/"release.json"))
        return
    if stage=="confirm":
        if lock(nets)!=read(OUT/"pilot"/"release.json"):
            raise ValueError("component seal changed")
        if any(folder.glob("*")):
            raise ValueError("confirmation already opened; use rescore")
    if stage=="pilot" and (OUT/"pilot"/"release.json").exists():
        raise ValueError("pilot already sealed")
    folder.mkdir(parents=True,exist_ok=True)
    build_forecasts(split,folder,nets)
    collect(folder,nets)
    results, statistics = rescore(split,folder)
    write(folder/"results.json",results)
    if stage=="pilot":
        write(folder/"power.json",power(statistics))
    print(stage,results["interval_count"],"simultaneous scalar intervals;",
          sum(row["public_witness"] for row in results["rows"].values()),"of 10 public witnesses passed")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","seal","confirm","rescore"))
    run(parser.parse_args().stage)
