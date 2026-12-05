"""Validate branch archive provenance and derive conditional verdicts from its intervals."""
from pathlib import Path
import sys

import numpy as np

from branches_run import HERE, SPEC, digest, read, rescore, write


def audit(directory):
    lock = read(directory/"forecast_lock.json")
    for name,key in (("calibration.json","calibration_sha256"),("summary_input.json","summary_input_sha256")):
        if digest(directory/name)!=lock[key]:
            raise ValueError("public archive provenance mismatch: "+name)
    if digest(HERE/"branches_candidates.py")!=lock["candidate_sha256"]:
        raise ValueError("candidate changed since lock")
    result = rescore(directory)
    if result!=read(directory/"results.json"):
        raise ValueError("offline rescore does not match results")
    sp = read(SPEC)["statistics"]
    decisions = []
    for k,case in result["items"].items():
        _,family,d = k.split("_")
        metrics,details = case["metrics"],case["details"]
        def lo(name):
            return metrics[name]["ci"][0]
        def hi(name):
            return metrics[name]["ci"][1]
        public = hi("public_eight_step_response_nrmse")<sp["loss_upper"] and hi("public_eight_step_absolute_nrmse")<sp["loss_upper"]
        summary = hi("summary_eight_step_response_nrmse")<sp["loss_upper"]
        tests, excluded = {}, []
        unresolved = ["source family across unrestricted representations"]
        if family=="B1":
            tests={"superposition":hi("normalized_superposition_rms")<0.05,
                   "basepoint_invariance":hi("normalized_base_dependence_rms")<0.05,
                   "order_effect":lo("action_order_effect_rms")>0.02,
                   "wrong_basis":lo("wrong_basis_response_nrmse")>0.02}
            claim="affine_superposition_and_order_effect"
            if tests["order_effect"]:
                excluded.append("commuting sampled actions on this joint chart and observed pair of words")
        elif family=="B2":
            tests={"shared_pulse":hi("labelled_pulse_response_nrmse")<0.05,
                   "support":lo("support_f1")>=0.95,
                   "label_permutation":lo("permuted_label_response_nrmse")>0.02}
            if int(d)>4:
                tests["rank"] = lo("rank_five_margin")>0 and details["worst_single_world_rank_margin"]>0
                if tests["rank"]:
                    excluded.append("rank<=4 linear factorization of the measured first-action response in the registered chart")
            claim="labelled_field_response"
            unresolved=["finite-size unrestricted B1 linear map","B4 with identical arms","B5 with zero lag"]
        elif family=="B3":
            tests={"exact":lo("exact_path_probability")>=0.95,"copy":hi("nonwrite_change_probability")<=0.01,
                   "full_cube":lo("full_truth_table_coverage")>=0.95,
                   "fixed_guard_interaction":lo("four_cell_mixed_difference_magnitude")>0.0004,
                   "missing_trigger":details["inactive_trigger_collision"] and details["missing_cell_collision"]}
            with np.load(directory/(k+"_forecast.npz")) as f:
                tests["fixed_side_matched"] = bool(np.all(f["x"][:,:,0]==f["x"][:,:1,0])
                                                    and np.all(f["ops"][:,:,0]==0))
            claim="unique_B3_within_P7_restricted_families"
            if all(tests.values()):
                excluded=["B1","B2","B4","B5"]
            unresolved=["unvisited read edge in separate rare-trigger control"]
        elif family=="B4":
            tests={"jump":lo("hard_guard_net_margin_at_finest_bracket")>0,
                   "location":hi("bracket_width")<0.001 and details["threshold_in_all_finest_intervals"],
                   "continuous_kink":lo("kink_net_slope_difference")>0,
                   "smooth_control":details["smooth_kink_null_max_margin"]<=0,
                   "equal_arms":hi("equal_arm_net_margin")<=0,
                   "bounded_slope":hi("bounded_slope_null_net_margin")<=0,
                   "single_side_ambiguity":details["single_side_collision"]}
            claim="guard_jump_under_declared_bound_and_separate_kink_witness"
            if tests["jump"]:
                excluded=["global Lipschitz<=0.5 alternative"]
            unresolved=["unbounded-slope smooth interpolants on finite queries","guard location on the one-sided control"]
        else:
            tests={"history_slope":lo("negative_lag_slope")>0.05,
                   "memory_gain":lo("order_one_minus_order_two_response")>0.02,
                   "kernel_error":hi("response_kernel_rmse")<0.05,
                   "companion":hi("companion_difference")<1.e-12,
                   "zero_lag":lo("zero_kernel_slope")>-.01 and hi("zero_kernel_slope")<.01,
                   "hidden_offset_control":details["same_history_hidden_init_worst_fork"]>0.2}
            claim="order_two_in_scalar_projection_and_B1_B5_equivalence"
            if tests["history_slope"]:
                excluded=["memoryless scalar transition under the given matched reset"]
            unresolved=["physical storage or implementation label under conjugate semantic interventions"]
        passed = public and all(tests.values())
        with np.load(directory/(k+"_forecast.npz")) as f:
            identical = np.array_equal(f["summary"],f["public"])
        decisions.append({"case":k,"query":claim,"status":claim if passed else "inconclusive",
            "S_postfit_difference_prediction":summary,"O_absolute_and_difference_prediction":public,
            "visibility_scope":"S deployment uses the public-data-trained candidate plus current public intervention schedule. This scores a restricted post-fit reader, not identification directly from legacy aggregate metrics.",
            "smallest_registered_sufficient_view_for_both_paths":("S" if identical else "O") if public else None,
            "S_and_O_identical_forecast_bytes":identical,"strict_minimality_proven":False,
            "V_F":"O projections are admissible; branch trials estimate sufficiency of O only",
            "intervention_availability":{"I0":case["i0_public"],"I1":case["i1_public"],"I2":case["i2"]},
            "I2_matched_replay_max":details["i2_replay_max_abs"],"witnesses":tests,
            "excluded":excluded,"equivalent":["B1 companion","B5 scalar AR(2)"] if family=="B5" and passed else [],
            "other_compatible_or_unresolved":unresolved,"scheduled":case["worlds_scheduled"],
            "scored":case["worlds_scored"]})
    return {"spec_sha256":digest(SPEC),"prediction_lock_sha256":digest(directory/"forecast_lock.json"),
            "answer_lock_sha256":digest(directory/"answer_lock.json"),"inference":"paired independent worlds conditional on fixed fits",
            "cases":decisions}


if __name__=="__main__":
    split = "pilot" if "--pilot" in sys.argv else "confirmation"
    folder = HERE/"branch_results"/split
    result = audit(folder)
    write(folder/"decisions.json",result)
    print(sum(c["status"]!="inconclusive" for c in result["cases"]),"/",len(result["cases"]),"case witnesses pass")
