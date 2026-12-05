"""Exhaustive, post-confirmation compression check on the binary simulator domain."""
import argparse
from itertools import product
import numpy as np

from evidence import ROOT, SPEC, Reader, dump, file_digest
from micro_audit import load, restore
from micro_models import roll


def check():
    cube = np.array(list(product((0.,1.),repeat=4)))
    words = np.array(list(product((0,1),repeat=8)))
    rw = [(x,j,b) for x in cube for j in range(4) for b in (0.,1.)]
    receivers = np.stack([x for x,j,b in rw])
    j = np.array([j for x,j,b in rw])
    changed = receivers.copy()
    changed[np.arange(len(j)),j] = [b for x,j,b in rw]
    weights_path = ROOT/"micro_evidence"/"weights.npz"
    weights = Reader(weights_path)
    rows = {}
    for seed in SPEC["micro"]["seeds_per_fitter"]:
        model = restore(weights,"B3",seed,"net")
        cand = restore(weights,"B3",seed,"candidate")
        rec = model.capture_registered(model.checkpoint(changed),("norm",))
        observed = rec["norm"]
        represented = receivers.copy()
        unmodified = np.sum(receivers**2,axis=1)-receivers[np.arange(len(j)),j]
        represented[np.arange(len(j)),j] = observed-unmodified
        np.testing.assert_array_equal(represented,changed)
        if tuple(rec)!=("norm",):
            raise ValueError("unexpected capture")
        # All eight-step schedules in batches; only the scalar recording was used to reconstruct the input.
        worst, differing = 0., 0
        for schedules in np.array_split(words,32):
            acts = np.tile(schedules,(len(j),1))
            pred = roll("B3",np.repeat(represented,len(schedules),axis=0),acts,cand.forward)
            truth = roll("B3",np.repeat(changed,len(schedules),axis=0),acts,model.forward)
            worst = max(worst,float(np.max(abs(truth-pred))))
            # For each fixed receiver, coordinate and schedule, compare the two possible donor bits.
            pairs = truth.reshape(len(cube),4,2,len(schedules),8,4)
            differing += int(np.any(pairs[:,:,0]!=pairs[:,:,1],axis=(-1,-2)).sum())
        rows[str(seed)]={"input_histories":len(rw),"action_words":len(words),"trajectories":len(rw)*len(words),
                         "max_path_difference":worst,"public_collisions_with_different_future":differing,
                         "scalar_bytes_per_input":observed.itemsize,"capture_keys":list(rec)}
    return {"purpose":"Post-confirmation exhaustion of the B3 scalar norm as a smaller sufficient alternative",
            "pure_simulation":True,"weights_sha256":file_digest(weights_path),
            "domain":"four binary visible coordinates, one replaced bit, eight binary actions; other donor coordinates have no effect",
            "rows":rows}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    result = check()
    destination=ROOT/"micro_evidence"/"auxiliary_norm.json"
    if args.record:
        dump(destination,result)
    elif result!=load(destination):
        raise ValueError("Exhaustive scalar readout differs from archive")
    print(result)
