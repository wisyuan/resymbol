"""Regression tests for the paired branch experiments. Uses development data only."""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import branches_candidates as candidates
import branches_worlds as worlds
from branches_run import HERE, SPEC, fitted_readers, phase2_summary, read, rescore
from branches_score import ALPHA, interval


class BranchExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.calibration = fitted_readers(read(SPEC))
        cls.bracket = cls.calibration["B4"]["guard_bracket"]

    def test_summary_reader_never_needs_private_base(self):
        r = worlds.make_request("B3",5,64,worlds.seeded(777,3),self.bracket)
        restricted = {k:v for k,v in r.items() if k!="x"}
        a = candidates.predict("B3",self.models["B3"],restricted,summary=phase2_summary())
        r["x"][:] = 1-r["x"]
        b = candidates.predict("B3",self.models["B3"],restricted,summary=phase2_summary())
        np.testing.assert_array_equal(a,b)

    def test_private_future_changes_score_without_changing_forecast(self):
        r = worlds.make_request("B1",2,48,worlds.seeded(777,1),self.bracket)
        pred = candidates.predict("B1",self.models["B1"],r)
        target = worlds.execute("B1",r,worlds.seeded(778,1))
        clean_loss = np.mean((pred-target)**2)
        wrong_loss = np.mean((pred-np.roll(target,1,axis=0))**2)
        self.assertGreater(wrong_loss,clean_loss+0.01)
        np.testing.assert_array_equal(pred,candidates.predict("B1",self.models["B1"],r))

    def test_reversal_preserves_spectrum_changes_labelled_pulse(self):
        matrix = worlds.field_matrix(8,0,1)
        bad = matrix[::-1,::-1]
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(matrix)),np.sort(np.linalg.eigvals(bad)))
        self.assertGreater(np.linalg.norm(matrix[:,2]-bad[:,2]),0.1)

    def test_guard_threshold_and_matched_donor(self):
        left,right = self.bracket
        self.assertLess(left,0.037)
        self.assertGreaterEqual(right,0.037)
        self.assertLess(right-left,0.001)
        for family,size in [("B1",2),("B2",8),("B3",5),("B4",1),("B5",2)]:
            with self.subTest(family=family):
                r = worlds.make_request(family,size,32,worlds.seeded(777,7),self.bracket)
                a = worlds.execute(family,r,worlds.seeded(779,7))
                b = worlds.execute(family,r,worlds.seeded(779,7),donor=True)
                np.testing.assert_array_equal(a,b)

    def test_companion_agrees_for_new_resets_and_changed_coordinates(self):
        r = worlds.make_request("B5",2,72,worlds.seeded(777,5),self.bracket)
        direct = worlds.execute("B5",r,worlds.seeded(8,7),sensor=False)
        np.testing.assert_allclose(direct,worlds.companion(r),atol=1e-13)
        observed = (direct[:,1,0,0]-direct[:,0,0,0])/(2*r["dose"])
        np.testing.assert_allclose(observed,-0.15,atol=1e-13)

    def test_rare_trigger_needs_one_factor_flip(self):
        states = np.array([[0,0,0,0,0],[0,0,0,1,0]],float)
        old = worlds.transition("B3",states,np.zeros(2,int),np.zeros(2,int))
        states[:,2] = 1
        new = worlds.transition("B3",states,np.zeros(2,int),np.zeros(2,int))
        self.assertTrue(np.all(new[:,3] != old[:,3]))
        np.testing.assert_array_equal(new[:,[0,1,4]],old[:,[0,1,4]])

    def test_probability_gate_keeps_uncertainty_at_zero_failures(self):
        ci = interval(np.zeros(1536),binary=True)["ci"]
        self.assertGreater(ci[1],0)
        self.assertLess(ci[1],0.01)
        self.assertAlmostEqual((1-ci[1])**1536,ALPHA/2,places=11)

    def test_tampered_archive_fails_before_scoring(self):
        base = HERE/"branch_results"/"pilot"
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for name in ("forecast_lock.json","answer_lock.json","calibration.json","summary_input.json","0_B1_2_forecast.npz"):
                shutil.copyfile(base/name,out/name)
            with (out/"0_B1_2_forecast.npz").open("ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(ValueError,"archive digest"):
                rescore(out)


if __name__=="__main__":
    unittest.main()
