"""Small boundary checks independent of the private replay cache."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from implemented_pipeline.combined_v3 import Evidence, Policy, v3_policy


def sample(seconds, segments=None, forest=None, dae=None, temp=None, errors=None):
    n = len(seconds)
    return Evidence(np.array(seconds) * 10**9,
                    np.ones(n) if segments is None else segments,
                    np.full(n, 1.05) if forest is None else forest,
                    np.full(n, 1.10) if dae is None else dae,
                    np.tile([1., 9.], (n, 1)) if errors is None else errors, 1,
                    np.full(n, 82.) if temp is None else temp)


class PolicyTests(unittest.TestCase):
    def test_strict_agreement_and_inclusive_gate(self):
        e = sample([0, 10, 20, 30], forest=[1, 1.12, 1.12, 1.01],
                   dae=[2, 1.02, 2, 2], errors=[[6., 4.]] * 4)
        np.testing.assert_array_equal(e.score(Policy()) > 1, [False, False, True, True])

    def test_gap_segment_and_disagreement(self):
        e = sample([0, 20, 40, 61, 71, 81, 91, 101], segments=[0, 0, 0, 0, 1, 1, 1, 1],
                   forest=[1.05] * 5 + [1., 1.05, 1.05])
        np.testing.assert_array_equal(e.age, [0, 20, 40, 0, 0, 0, 0, 10])
        np.testing.assert_array_equal(e.score(Policy(persistence_seconds=40)) > 1,
                                      [False, False, True, False, False, False, False, False])

    def test_peak_expires_and_never_backfills(self):
        e = sample([0, 20, 40, 60, 80], temp=[70, 82, 70, 70, 70])
        p = Policy(persistence_seconds=40, temperature_floor=82, peak_minutes=1)
        np.testing.assert_array_equal(e.score(p) > 1, [False, False, True, True, False])
        for end in range(1, 6):
            prefix = sample([0, 20, 40, 60, 80][:end], temp=[70, 82, 70, 70, 70][:end])
            np.testing.assert_array_equal(prefix.score(p), e.score(p)[:end])

    def test_peak_reset(self):
        e = sample([0, 10, 20, 30, 51, 61], temp=[82, 83, 70, 70, 70, 70],
                   dae=[2, 1, 2, 2, 2, 2])
        p = Policy(persistence_seconds=10, temperature_floor=80, peak_minutes=30)
        self.assertFalse((e.score(p) > 1).any())

    def test_undefined_oil_share(self):
        e = sample([0, 10], errors=[[0, 0], [0, 0]], forest=[1.05, 1.12])
        np.testing.assert_array_equal(e.score(Policy()) > 1, [False, True])

    def test_v3_threshold_and_rejection_of_long_cool_agreement(self):
        p = v3_policy(81.55)
        e = sample([0, 20, 40, 60, 80, 100], temp=[80, 80, 80, 80, 81.54999999999998, 80])
        np.testing.assert_array_equal(e.score(p) > 1, [False, False, False, False, True, True])

    def test_no_agreement(self):
        e = sample([0, 10], forest=[.8, .9])
        self.assertFalse((e.score(v3_policy(81.55)) > 1).any())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            sample([10, 10])
        with self.assertRaises(ValueError):
            sample([0], errors=[[-1, 1]])


if __name__ == "__main__":
    unittest.main()
