"""Assemble the P17 power register and P24 decisions from the locked simulations."""
import numpy as np

from branches_score import interval, world_mean
from phase3_io import HERE, check_release, digest, read


def verify_count(condition, message):
    if not condition:
        raise ValueError(message)


def collect_power():
    sources = {"information_controls":"controls/power.json","synthetic_branches":"branch_results/pilot/power.json",
               "toy_views":"models/micro_pilot/power.json","toy_transfer":"transfer/pilot/power.json"}
    return {"familywise_alpha":.05,"reserved_scalar_intervals":4096,
            "population":"independent simulated worlds conditional on the registered map or fixed toy fit",
            "sources":{k:{"file":v,"sha256":digest(HERE/v),"pilot_design":read(HERE/v)} for k,v in sources.items()}}


def toy_view_rows():
    result = read(HERE/"models/micro_evidence/results.json")
    limits = read(HERE/"protocol.json")["thresholds"]
    rows = []
    for r in result["rows"]:
        passed = []
        for name, v in r["views"].items():
            if (v["response_nrmse"][2] < limits["absolute_response_rmse"] and
                    v["eight_step_absolute_nrmse"][2] < limits["absolute_response_rmse"] and
                    v["worlds_below_005"]["ci"][0] >= limits["exact_rollout_rate"]):
                passed.append(name)
        if "S" in passed:
            efficient = ["S"]
        elif "O" in passed:
            efficient = ["O"]
        else:
            efficient = [n for n in ("V_aux","V_state") if n in passed] or [n for n in passed if n=="F"]
        rows.append({"case":r["key"],"intervention":r["iv"],"scheduled_worlds":r["count"],"invalid":r["invalid"],
                     "verified_sufficient_views":efficient,"verdict":"empirical_sufficiency" if passed else "inconclusive",
                     "scope":"tested readers on one fixed fitted simulator; compressed retest collects only the registered state",
                     "eight_step_nrmse":{k:v["response_nrmse"] for k,v in r["views"].items()},
                     "worlds_below_threshold":{k:v["worlds_below_005"] for k,v in r["views"].items()},
                     "paired_differences_vs_F":r.get("gain_vs_full",{}),"strict_necessity":False})
    verify_count(len(rows)==72 and sum(r["invalid"] for r in rows)==0,"unexpected toy confirmation coverage")
    return rows


def summary_path_loss(case):
    """Descriptive check on both absolute paths; S can predict a linear difference without a base."""
    directory = HERE/"branch_results/confirmation"
    with np.load(directory/(case+"_forecast.npz")) as f, np.load(directory/(case+"_answers.npz")) as a:
        squared = ((f["summary"].astype(float)-a["truth"])/f["scale"])**2
        return interval(world_mean(squared),root=True)


def build():
    controls = read(HERE/"controls/test/scores.json")
    branches = read(HERE/"branch_results/confirmation/results.json")["items"]
    decisions = read(HERE/"branch_results/confirmation/decisions.json")["cases"]
    transfer = read(HERE/"transfer/confirmation/results.json")
    toy = toy_view_rows()
    verify_count(len(controls)==15 and len(branches)==len(decisions)==9 and len(transfer["rows"])==10,"missing simulation batteries")
    return {"scope":"proof track: finite observation laws and synthetic dynamical systems",
            "global_release_sha256":check_release(),"scope_amendment_sha256":digest(HERE/"registration/simulation_scope.json"),
            "controls":{k:{"verdict":v["verdict"],"smallest_verified_views":v["minimum_verified_views"],
                           "scope":v["basis"],"worlds":v["worlds"],"missing":max(z["missing"] for z in v["effects"].values()),
                           "comparisons":{key:{"response_nrmse":z["response_nrmse"],"interval":z["simultaneous_ci"],
                                "vs_full":z["gain_ci"],"total_variation_of_transcripts":z["semantic_bit_TV"]}
                                for key,z in v["effects"].items()}} for k,v in controls.items()},
            "branch_witnesses":[{**row,"metrics":branches[row["case"]]["metrics"],
                 "post_confirmation_summary_absolute_nrmse":summary_path_loss(row["case"])} for row in decisions],
            "toy_view_experiments":toy,"toy_property_transfer":transfer,
            "post_confirmation_B3_scalar_exhaustion":read(HERE/"models/micro_evidence/auxiliary_norm.json"),
            "interpretation":{"S":"pre-existing public summary and specified deployment queries; branch readers already learned on public development episodes",
                "O":"full permitted public reset, history, query and actions",
                "V":"declared subset of accessible simulation registers",
                "F":"all registered blocks at the causal cutoff",
                "view_principle":"Multiple sufficient views can coexist. The subset and conjugacy certificates identify exactly which minimality/equivalence claims hold.",
                "public_synthetic_branches":"V and F can project to O. These inclusion bounds do not estimate any advantage of additional recording.",
                "simultaneous_intervals":"Binary controls use exact limits. Continuous toy/field intervals are approximate when identified as t or delta methods. Use deterministic or exact-law certificates for universal claims."}}
