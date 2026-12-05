"""Seal the shared design before confirmation; later invocations verify the first seal."""
from phase3_io import HERE, ROOT, check_release, digest, read, write

LOCKED = [
    "protocol.json", "branches_spec.json", "transfer_spec.json", "models/spec.json",
    "control_model.py", "control_worker.py", "control_score.py", "controls.py", "reference_panel.py",
    "public_panel.json", "public_panel_forecasts.npz", "controls/negative_controls.json",
    "controls/power.json", "controls/pilot/forecast_lock.json", "controls/pilot/decision_lock.json",
    "branches_candidates.py", "branches_worlds.py", "branches_score.py", "branches_run.py",
    "branch_results/pilot/forecast_lock.json", "branch_results/pilot/power.json",
    "../core/blind_protocol.json", "../equations/mismatch_metrics.json", "../equations/mismatch_predictions.zip",
]


def freeze():
    path = HERE/"release.json"
    if path.exists():
        return check_release()
    for name in ("controls/test/forecast_lock.json","branch_results/confirmation/forecast_lock.json",
                 "models/micro_evidence/forecast_seal.json","transfer/confirmation/forecast_lock.json"):
        if (HERE/name).exists():
            raise RuntimeError("confirmation already exists: " + name)
    files = [(HERE/name).resolve() for name in LOCKED]
    registered_model_spec = HERE/"models/spec.json"
    original_spec = HERE/"registration/initial_model_spec.json"
    if read(HERE/"controls/power.json")["power_mc_lower_95"]<.90:
        raise ValueError("pilot power gate failed")
    write(path, {"stage":"global design fixed before first confirmation",
                 "locked":{p.relative_to(ROOT).as_posix():digest(original_spec if p==registered_model_spec else p) for p in files},
                 "independent_component_pilots":"transfer and model calibration may finish independently under the locked specifications; each uses a separate prospective release before its own confirmation",
                 "world_population":"fixed checkpoints or map, with random worlds; no learned-weight population inference"})
    return check_release()


if __name__=="__main__":
    print(freeze())
