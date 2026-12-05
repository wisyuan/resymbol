"""Regression tests for causal cutoffs, necessary observations and evidence seals."""
import shutil
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from control_model import BLOCKS, VIEWS, diagnostic, execute_future, fit, inputs, predict, request
from control_score import binomial, blind_score, score, tv
from phase3_io import HERE, read, write


class PhaseThreeTests(unittest.TestCase):
    def setUp(self):
        self.rule, self.masks, self.actions = inputs(np.random.default_rng(68111),128)
        self.public, self.blocks = diagnostic("shares","I0",self.rule,self.masks)

    def test_all_maximal_subviews_have_same_entire_law(self):
        for view in VIEWS:
            self.assertEqual(tv("shares","I0",view),float(view=="F"))
        self.assertEqual(tv("local","I0","V_a"),1)
        self.assertEqual(tv("local","I0","V_bc"),0)

    def test_changed_intervention_without_more_observations(self):
        self.assertEqual(tv("public_probe","I0","O"),0)
        self.assertEqual(tv("public_probe","I1","O"),1)
        self.assertEqual(tv("exchange_gate","I1","F"),0)
        self.assertEqual(tv("exchange_gate","I2","F"),1)

    def test_physical_collection_with_disabled_blocks(self):
        for view,subset in VIEWS.items():
            obs,blocks = diagnostic("shares","I1",self.rule,self.masks,keep=subset)
            self.assertEqual(set(blocks),set(subset))
            wire = request(view,obs,blocks,self.actions,[1.])
            self.assertEqual(set(wire)&set(BLOCKS),set(subset))
            self.assertEqual("obs" in wire,view!="S")
            self.assertTrue(all(not value.flags.writeable for value in wire.values()))

    def test_future_not_visible_and_replay_uses_matched_noise(self):
        wire = request("F",self.public,self.blocks,self.actions,[1.])
        model = fit(wire,self.rule)
        out = predict(wire,model)
        target = execute_future(self.rule,self.actions)
        np.testing.assert_array_equal(out,target)
        with self.assertRaises(ValueError):
            predict(dict(wire,targets=target),model)
        self.assertGreater(np.square(out-target[::-1]).mean(),0)

    def test_inaccessible_initial_states_remain_unresolved(self):
        for policy in ("I0","I1","I2"):
            self.assertEqual(tv("unexcited",policy,"F"),0)

    def test_all_success_interval_is_non_degenerate(self):
        alpha = 0.05/4096
        ci = binomial(2048,2048,alpha)
        self.assertLess(ci[0],1)
        self.assertGreater(ci[0],.95)
        self.assertGreater(binomial(0,2048,alpha)[1],0)

    def test_corrupted_forecast_and_changed_reveal_rejected(self):
        original = HERE/"controls"/"pilot"
        cfg = read(HERE/"protocol.json")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"archive"
            shutil.copytree(original,p)
            r = read(p/"source_reveal.json")
            r["decision_lock"] = "0"*64
            write(p/"source_reveal.json",r)
            with self.assertRaisesRegex(ValueError,"source mapping"):
                score(p,cfg)
            with (p/"forecasts.npz").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError,"sealed artifact changed"):
                blind_score(p,cfg)


if __name__=="__main__":
    unittest.main()
