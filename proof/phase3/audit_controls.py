"""P24 replay of raw acquisition, per-view prediction seals and all information decisions."""
from itertools import combinations
import numpy as np

from control_model import BLOCKS, VIEWS, diagnostic, execute_future, predict, request
from controls import sample
from control_score import score
from phase3_io import HERE, check_release, digest, read
from reference_panel import numbers


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    config = read(HERE/"protocol.json")
    cfg = config["information_controls"]
    directory = HERE/"controls"/"test"
    manifest = read(directory/"manifest.json")
    require(manifest["release_sha256"] == check_release(), "unregistered confirmation")
    rows = score(directory,config)
    require(rows == read(directory/"scores.json"), "scores differ")
    models = read(directory/"models.json")
    panel = numbers(read(HERE/"public_panel.json"))
    mapping = read(directory/"source_reveal.json")["cases"]
    replayed = 0
    checked_futures = 0
    with (np.load(directory/"forecasts.npz") as forecasts, np.load(directory/"targets.npz") as targets,
          np.load(directory/"diagnostic_traces.npz") as traces):
        expected = {f"{opaque}-{pol}-{view}" for opaque in mapping for pol in cfg["interventions"] for view in VIEWS}
        require(set(forecasts.files) == set(models) == set(manifest["view_schema"]) == expected,"missing cells")
        require(set(targets.files)==set(mapping),"missing world group")
        for opaque, kind in mapping.items():
            rule, masks, actions = sample(kind,"test")
            np.testing.assert_array_equal(traces[opaque+"_actions"],actions)
            np.testing.assert_array_equal(traces[opaque+"_masks"],masks)
            np.testing.assert_array_equal(targets[opaque],execute_future(rule,actions))
            checked_futures += len(rule)
            for policy in cfg["interventions"]:
                logged = traces[opaque+"_"+policy]
                require(logged.shape==(len(rule),2,4),"wrong time cutoff or tensor width")
                for view, allowed in VIEWS.items():
                    sensor, blocks = diagnostic(kind,policy,rule,masks,keep=allowed)
                    np.testing.assert_array_equal(sensor,logged[:,:,0])
                    for idx,k in enumerate(BLOCKS,1):
                        if k in blocks:
                            np.testing.assert_array_equal(blocks[k],logged[:,:,idx])
                    msg = request(view,sensor,blocks,actions,panel)
                    key = f"{opaque}-{policy}-{view}"
                    require({k:list(x.shape) for k,x in msg.items()}==manifest["view_schema"][key],"schema mismatch")
                    np.testing.assert_array_equal(predict(msg,models[key]),forecasts[key])
                    replayed += 1
    for policy in cfg["interventions"]:
        shares = rows[f"shares/{policy}"]
        require(shares["verdict"]=="full_necessary_in_registered_partition" and shares["minimum_verified_views"]==["F"],"failed positive")
        require(rows["local/"+policy]["minimum_verified_views"]==["V_a"],"missed sufficient subview")
        require(rows["unexcited/"+policy]["minimum_verified_views"]==[],"false discovery from unexcited trace")
    require(rows["public_probe/I0"]["minimum_verified_views"]==[] and rows["public_probe/I1"]["minimum_verified_views"]==["O"],"incorrect public effect")
    require(rows["exchange_gate/I1"]["minimum_verified_views"]==[] and rows["exchange_gate/I2"]["minimum_verified_views"]==["F"],"incorrect joint effect")
    return {"sealed_view_cells":replayed,"unique_confirmation_worlds":checked_futures,"worlds_per_fixture":cfg["worlds"]["test"],
            "decision_lock":digest(directory/"decision_lock.json"),"collector_axes":"two diagnostic events; public sensor and three state shares"}


if __name__=="__main__":
    print(audit())
