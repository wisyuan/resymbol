"""Score sealed blind decisions against the P7 registration, after private labels open."""

from math import sqrt


def count_rate(results):
    """Point acceptance and a Wilson 95% interval over independent worlds."""
    hits = sum(results)
    n = len(results)
    if not n:
        raise ValueError("missing challenge worlds")
    rate, z = hits / n, 1.95996398454
    denom = 1 + z*z/n
    center = (rate + z*z/(2*n))/denom
    spread = z*sqrt(rate*(1-rate)/n + z*z/(4*n*n))/denom
    return {"successes": hits, "worlds": n, "rate": rate, "ci95": [max(0, center-spread), min(1, center+spread)]}


def score_verdict(challenge, decision):
    verdict = decision["verdict"]
    if challenge == "parity":
        return (verdict == "identified" and decision["benchmark_winner"] == "B3"
                and decision["compatible"] == ["B3"] and set(decision["excluded"]) == {"B1", "B2", "B4", "B5"})
    if challenge == "twins":
        return (verdict == "observationally_equivalent" and all(n not in decision["excluded"] for n in ("B1", "B5"))
                and any({"B1", "B5"} <= set(block["members"]) for block in decision["equivalence_blocks"]))
    if challenge in {"hidden_initial", "rare_trigger", "smooth_guard", "occluded"}:
        return verdict == "inconclusive" and bool(decision["compatible"])
    if challenge == "outside":
        return verdict == "out_of_family" and len(decision["excluded"]) == 5 and not decision["compatible"]
    if challenge == "hybrid":
        return verdict == "mixed" and len(decision["segments"]["positions"]) >= 2
    raise ValueError(f"unregistered categorical challenge {challenge}")


def acceptance_by_world(grouped, settings):
    """One record per independent world; twin sources and matched arms stay together."""
    challenges = {"parity", "twins", "hidden_initial", "rare_trigger", "smooth_guard", "hybrid", "outside"}
    if set(grouped) != challenges:
        raise ValueError(f"challenge coverage differs from protocol: {set(grouped) ^ challenges}")
    summary = {}
    for challenge, observations in grouped.items():
        if len(observations) < settings["min_worlds_per_test_seed"]:
            raise ValueError(f"too few independent worlds in {challenge}")
        totals = count_rate([score_verdict(challenge, d) for d in observations.values()])
        target = {"twins": settings["min_equivalent_member_coverage"],
                  "hidden_initial": settings["min_inconclusive_rate_insufficient"],
                  "rare_trigger": settings["min_inconclusive_rate_insufficient"],
                  "smooth_guard": settings["min_inconclusive_rate_insufficient"]}.get(
                      challenge, settings["min_positive_identification_rate"])
        if totals["rate"] < target:
            raise ValueError(f"{challenge} acceptance {totals['rate']:.4f} below {target}")
        if challenge == "twins":
            singles = sum(d["verdict"] == "identified" for d in observations.values())
            if singles > settings["max_equivalent_false_singletons"]:
                raise ValueError("false singleton for observational twins")
        summary[challenge] = totals
    return summary
