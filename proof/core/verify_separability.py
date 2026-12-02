"""Count separated probe axes across the five calibrated worlds.

Each D1–D6 axis is worth at most one. For regimes that agree, the only
quantitative contrast used in this calibration is an absolute difference of
at least 0.30 in off-target response share on the four-coordinate, +0.15 D4
intervention. This is an effect-size decision, not an uncertainty estimate.
"""

from copy import deepcopy
from itertools import combinations
import json

from diagnostics import validate_metrics_schema
from verify_gate import BRANCHES, ROOT


AXES = ("d1", "d2", "d3", "d4", "d5", "d6")
MATCHED_D4_GAP = 0.30
# Design metadata from the revision experiments in each toy_sim.py.
REVISION_SCOPE = {"B1": "prospective", "B2": "prospective", "B3": "prospective",
                  "B4": "prospective", "B5": "retrospective"}


def load_profiles():
    profiles = {}
    for task, (_, folder) in BRANCHES.items():
        expected = f"B{task[1:]}"
        path = ROOT / "branches" / folder / "metrics.json"
        profile = json.loads(path.read_text(encoding="utf-8"))
        validate_metrics_schema(profile)
        if profile["branch_id"] != expected:
            raise ValueError(f"{path}: expected branch_id {expected}")
        if "matched_d4_4" in profile:
            # Apply exactly the same finite-value, range and regime checks
            # to the matched intervention as to the main D4 measurement.
            validate_metrics_schema({**profile, "d4": profile["matched_d4_4"]})
        profiles[expected] = profile
    if profiles.keys() != REVISION_SCOPE.keys():
        raise ValueError("the five branches B1 through B5 are required")
    return profiles


def separated_axes(left, right):
    reasons = {}
    for axis in AXES:
        if axis == "d5" and REVISION_SCOPE[left["branch_id"]] != REVISION_SCOPE[right["branch_id"]]:
            continue
        a, b = left[axis]["regime"], right[axis]["regime"]
        if a != b:
            reasons[axis] = f"{a}/{b}"
        elif axis == "d4" and "matched_d4_4" in left and "matched_d4_4" in right:
            share_a = left["matched_d4_4"]["off_target_spillover"]
            share_b = right["matched_d4_4"]["off_target_spillover"]
            gap = abs(share_a - share_b)
            if gap >= MATCHED_D4_GAP:
                reasons[axis] = f"matched spillover {share_a:.4f}/{share_b:.4f}, gap {gap:.4f}"
    return reasons


def require_two(label, axes):
    if len(axes) < 2:
        found = ", ".join(axis.upper() for axis in axes) or "none"
        raise AssertionError(f"{label}: only {len(axes)} separating axes ({found}); require >= 2")


def negative_controls(measured):
    """Exercise the same pair rejection path used on the experimental profiles."""
    base = deepcopy(measured)
    base["branch_id"] = "B1"
    base["d4"].update(regime="dense_global", sparsity_ratio=0.1, off_target_spillover=0.9)
    base["matched_d4_4"] = base["d4"].copy()

    def expect_rejection(other, expected_axes):
        axes = separated_axes(base, other)
        assert set(axes) == expected_axes, axes
        try:
            require_two("negative control", axes)
        except AssertionError:
            return
        raise AssertionError("negative control incorrectly accepted")

    other = deepcopy(base)
    other["branch_id"] = "B2"
    expect_rejection(other, set())  # relabel an identical record
    other["d4"].update(regime="sparse_local", sparsity_ratio=0.9, off_target_spillover=0.02)
    other["matched_d4_4"] = other["d4"].copy()
    expect_rejection(other, {"d4"})  # regime and two continuous differences on the same axis
    other["d4"]["regime"] = base["d4"]["regime"]
    other["d3"]["regime"] = "scaling" if base["d3"]["regime"] == "saturated" else "saturated"
    require_two("matched positive control", separated_axes(base, other))
    del other["matched_d4_4"]
    expect_rejection(other, {"d3"})  # an unmatched main D4 gap cannot supply the second axis
    other["branch_id"] = "B5"
    other["d5"]["regime"] = "full_state_rewrite"
    expect_rejection(other, {"d3"})  # retroactive and prospective revision have different targets


def main():
    profiles = load_profiles()
    negative_controls(profiles["B1"])
    names = sorted(profiles)
    matrix = {left: {right: 0 for right in names} for left in names}
    results = {}
    for left, right in combinations(names, 2):
        axes = separated_axes(profiles[left], profiles[right])
        matrix[left][right] = matrix[right][left] = len(axes)
        results[f"{left}/{right}"] = axes
    print("    " + " ".join(names))
    for left in names:
        print(left, " ".join(f"{matrix[left][right]:2d}" for right in names))
    failures = []
    for pair, axes in results.items():
        print(pair, " ".join(f"{key.upper()}({value})" for key, value in axes.items()))
        try:
            require_two(pair, axes)
        except AssertionError as exc:
            failures.append(str(exc))
    print(f"{len(results) - len(failures)}/{len(results)} pairs separated on >= 2 axes")
    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    main()
