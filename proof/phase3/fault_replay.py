"""Post-freeze fault injection on the existing synthetic calibration pool."""
import argparse
import numpy as np

from control_model import BLOCKS, diagnostic, execute_future, fit, request
from controls import CFG, remote_predict, sample
from phase3_io import HERE, read, write
from reference_panel import numbers


def replay():
    rule,masks,actions = sample("exchange_gate","calibration")
    n = len(rule)
    # Each donor checkpoint is reachable with context 0 or context 1. Pair with
    # a different donor for the same receivers, keeping rule, mask and actions fixed.
    context = np.random.default_rng(61217).integers(2,size=n,dtype=np.uint8)
    wrong = np.roll(context,1)
    def patched(donor):
        _,blocks = diagnostic("exchange_gate","I2",rule,masks,swapped=donor)
        return np.bitwise_xor.reduce(np.stack([blocks[k][:,-1] for k in BLOCKS]),axis=0)
    sham = patched(np.zeros_like(context))
    matched, swapped = patched(context), patched(wrong)
    if sham.any() or not np.array_equal(matched,rule*context) or not np.array_equal(swapped,rule*wrong):
        raise ValueError("checkpoint substitution disagrees with a directly reset context")
    mismatched_effects = int((matched!=swapped).sum())
    if not 0 < mismatched_effects <= int((context!=wrong).sum()):
        raise ValueError("wrong-donor intervention is ineffective")
    rule,masks,actions = sample("shares","calibration")
    obs,blocks = diagnostic("shares","I0",rule,masks)
    panel = numbers(read(HERE/"public_panel.json"))
    train_rule, train_masks, train_ops = sample("shares","train")
    train_obs, train_blocks = diagnostic("shares","I0",train_rule,train_masks)
    model = fit(request("F",train_obs,train_blocks,train_ops,panel),train_rule)
    private_targets = execute_future(rule,actions)
    losses, predictions = [], []
    for target in (private_targets,private_targets[::-1]):
        msg = request("F",obs,blocks,actions,panel)
        pred = remote_predict(msg,model)
        predictions.append(pred)
        losses.append(float(np.mean((pred-target)**2)))
    if not np.array_equal(*predictions) or losses[0]!=0 or losses[1]<=0:
        raise ValueError("future replacement control failed")
    return {"purpose":"supplemental engineering audit on calibration data; no confirmation measurements changed",
            "independent_worlds":n,"donor_context_mismatches":int((context!=wrong).sum()),
            "measured_changed_responses":mismatched_effects,"sham_changed_responses":int(sham.sum()),
            "direct_context_reset_matches_both":True,"isolated_forecasts_bit_identical":True,
            "private_answer_original_then_permuted_mse":losses}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    result = replay()
    path = HERE/"controls/fault_replay.json"
    if p.parse_args().record:
        write(path,result)
    elif read(path)!=result:
        raise ValueError("fault replay differs from recorded observations")
    print(result)
