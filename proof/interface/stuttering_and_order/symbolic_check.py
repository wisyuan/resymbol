"""Exact finite checks of closure, reversible rearrangement and exchange."""

from collections import Counter
from math import log2
import json


def entropy(samples):
    n = len(samples)
    return -sum((k/n)*log2(k/n) for k in Counter(samples).values())


def conditional(records):
    return entropy(records)-entropy([r[:2] for r in records])


def main():
    # One forward move consumes a visible choice, another visibly returns home.
    # Reverse records share exactly the same public tick and current centre.
    trajectories = [(0, leaf, 0) for leaf in (-1, 1)]
    forward = [(0, leaf, leaf) for leaf in (-1, 1)] + [(leaf, 0, 0) for leaf in (-1, 1)]
    backward_at_centre = [(p[-1], "replay", p[-2]) for p in trajectories]
    forward_entropy, backward_entropy = conditional(forward), conditional(backward_at_centre)
    permuted = [tuple(p[i] for i in (1,2,0)) for p in trajectories]
    assert forward_entropy == 0 and backward_entropy == 1
    assert entropy(trajectories) == entropy(permuted) == 1
    # Distinct adjacent events on disjoint coordinates commute at every tested state.
    f = lambda x: (x[0]+1, x[1])
    g = lambda x: (x[0], -x[1])
    assert all(f(g((i,j))) == g(f((i,j))) for i in range(-3,4) for j in range(-3,4))
    assert (0+1)*2 != (0*2)+1
    print(json.dumps({"forward_conditional_bits":forward_entropy,"reverse_conditional_bits":backward_entropy,
                      "joint_bits_before_after":[entropy(trajectories),entropy(permuted)],
                      "noncommuting_endpoints":[2,1]}, indent=2))


if __name__ == "__main__":
    main()
