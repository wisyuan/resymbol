"""Deterministic tests for the synthetic P23 recording and intervention interface."""
import unittest

import numpy as np

from evidence import SPEC, exact_count
from micro import BLOCKS, fork, read, world
from micro_models import Network, fitted


class ToyCheckpoints(unittest.TestCase):
    def test_chart_preserves_all_thresholds(self):
        for seed in SPEC["micro"]["seeds_per_fitter"]:
            net=Network("B4",seed)
            x = np.array([[-.25],[-.125],[0.],[.125],[.25]])
            np.testing.assert_array_equal(net.decode(net.checkpoint(x)),x)

    def test_register_is_read_by_actual_forward(self):
        x = np.array([[.3,-.4]])
        net,*_ = fitted("B1",4101,SPEC["micro"],SPEC["splits"])
        reg = net.checkpoint(x)
        np.testing.assert_array_equal(net.forward(x,0),net.forward_registered(reg,0))
        reg[0,0] = net.checkpoint(np.array([1.]))
        self.assertGreater(float(np.max(abs(net.forward(x,0)-net.forward_registered(reg,0)))),.2)

    def test_disabled_hooks_do_not_compute_features(self):
        net = Network("B2",4103)
        net.features = lambda _: self.fail("features accessed by a disabled hook")
        for v in ("S","O","V_state","V_aux"):
            out = net.capture(np.array([[0.,1.,0.]]), BLOCKS[v])
            self.assertEqual(tuple(out),BLOCKS[v])

    def test_missing_donor_ambiguous_with_same_public_receiver(self):
        public = np.array([[.2, -.3],[.2,-.3]])
        donor = np.array([[.8,1.],[-.6,1.]])
        j = np.zeros(2,dtype=int)
        actions = np.zeros((2,8),dtype=int)
        target,_ = fork(public,donor,j,actions,"I2","B1")
        net,_,decoder,_,prior = fitted("B1",4101,SPEC["micro"],SPEC["splits"])
        for v in ("O","V_state"):
            rec=net.capture(target,BLOCKS[v])
            values=read(v,decoder,prior,public,rec,j,"I2","B1")
            if v=="O":
                np.testing.assert_array_equal(values[0],values[1])
            else:
                np.testing.assert_allclose(values,target,atol=1e-12)

    def test_coverage_and_disjoint_retests(self):
        self.assertGreater(exact_count([True]*1024)["ci"][0],.95)
        self.assertLess(exact_count([True]*1024)["ci"][0],1.)
        x,*_ = world("pilot","B2",4103,12)
        y,*_ = world("compression_retest","B2",4103,12)
        self.assertFalse(np.array_equal(x,y[:len(x)]))


if __name__=="__main__":
    unittest.main()
