"""Replay saved public resets on fixed toy operators and independently check held-out forecasts."""
import numpy as np

from models.evidence import Reader
from models.micro_models import roll
from phase3_io import digest, read
from transfer_assays import reader, field_operator
from transfer_run import OUT, SPEC, checkpoints, fingerprint, lock, rescore


def audit():
    nets = checkpoints()
    directory = OUT/"confirmation"
    pilot = OUT/"pilot"
    release = read(pilot/"release.json")
    seal = read(directory/"forecast_lock.json")
    if lock(nets)!=release or seal["component_release"]!=digest(pilot/"release.json"):
        raise ValueError("confirmation has no matching prospective release")
    results,_ = rescore("test",directory)
    if results!=read(directory/"results.json"):
        raise ValueError("saved point estimates or intervals differ")
    fits = read(directory/"calibration.json")
    public, measured = Reader(directory/"forecasts.npz"),Reader(directory/"responses.npz")
    examples = [0,17,89,413,SPEC["worlds"]["test"]-1]
    replay_count = 0
    try:
        for (mode,seed),(net,_) in nets.items():
            key = f"{mode}/{seed}"
            if fingerprint(net)!=seal["checkpoint_sha256"][key]:
                raise ValueError("confirmation used different toy weights")
            fit = {k:np.asarray(v) for k,v in fits[key].items()}
            for name in sorted(public.names):
                if not (name.startswith(key+"/") and name.endswith("_reset")):
                    continue
                stem = name.removesuffix("_reset")
                x,actions = public[name][examples], public[stem+"_actions"][examples]
                cand = roll(mode,x,actions,lambda state,a: reader(mode,fit,state,a))
                truth = roll(mode,x,actions,net.forward)
                np.testing.assert_allclose(cand,public[stem][examples],atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(truth,measured[stem][examples],atol=1e-12,rtol=1e-12)
                replay_count += len(examples)
            if mode=="B2":
                x = public[key+"/base"][examples]
                scan = field_operator(net.forward,x,public[key+"/dose"].item(),0)
                np.testing.assert_allclose(scan,measured[key+"/rank_operator"][examples],atol=1e-12,rtol=1e-12)
    finally:
        public.data.close()
        measured.data.close()
    print(f"{results['interval_count']} intervals rescored from all worlds; {replay_count} paired simulator/reader trajectories replayed")


if __name__ == "__main__":
    audit()
