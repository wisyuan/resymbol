"""Four-cell finite differences, gated independent replay and noninjectivity witnesses."""

import itertools
import json
import sympy as sp


def main():
    a, b, bias, interaction = sp.symbols("a b bias interaction")
    y = lambda i,j: bias + a*i+b*j+interaction*i*j
    c00,c01,c10,c11 = [y(i,j) for i,j in itertools.product(range(2),repeat=2)]
    contrast = sp.expand(c11-c10-c01+c00)
    assert contrast == interaction
    assert sp.expand(((c11-c01)-(c10-c00)).subs(interaction,0)) == 0
    assert sp.expand(((c11-c10)-(c01-c00)).subs(interaction,0)) == 0
    assert contrast.subs(interaction,1) == 1
    sensor = lambda x,bit: x+int(bit)
    assert sensor(0, True) == sensor(1, False)
    assert (sensor(-.25, False) >= 0) != (sensor(.25, False) >= 0)
    for initial in itertools.product(range(3), (False,True)):
        for ops in itertools.product(itertools.product((-1,1), (False,True)), repeat=3):
            x, bit = initial
            for dx, flip in ops:
                x, bit = x+dx, bit ^ flip
            direct = initial[0]+sum(u for u,_ in ops), bool(initial[1]^(sum(f for _,f in ops)%2))
            for pos in range(1,5):
                assert (x,bit if pos==4 else None) == (direct[0],direct[1] if pos==4 else None)
    print(json.dumps({"additive_contrast":0,"product_contrast":1,"alias_coordinate":1,
                      "fixed_bit_threshold_outputs":[False,True],
                      "finite_product_replays":6*4**3}, indent=2))


if __name__ == "__main__":
    main()
