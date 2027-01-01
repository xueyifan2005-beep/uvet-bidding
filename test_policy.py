"""Unit tests run without the dataset. Two additional checks use the prepared logs."""

import unittest
from dataclasses import astuple

import numpy as np
from scipy.optimize import linprog

from evaluate import at_reference, fit_excluding, load, mix, random_blocks
from policy import CAPS, Log, allocate, coverage, group_totals
from prepare import DATA, SHAPE


class PolicyTests(unittest.TestCase):
    def test_allocation_matches_independent_lp(self):
        rng = np.random.default_rng(57)
        for _ in range(6):
            totals = np.full((4, 5, 3), 500.0)
            totals[:, :, 1] = np.linspace(0.5, 1.5, 5) + rng.uniform(
                -0.08, 0.08, (4, 5)
            )
            totals[:, :, 2] = rng.random((4, 5))
            cost, value = totals[:, :, 1], totals[:, :, 2]
            for cap, weights in zip(CAPS, allocate(totals)):
                if cap not in (0.95, 0.98, 1.0, 1.04):
                    continue
                budget = cost[:, 2].sum() * cap
                exact = linprog(
                    -value.ravel(),
                    A_ub=[cost.ravel()],
                    b_ub=[budget],
                    A_eq=np.repeat(np.eye(4), 5, axis=1),
                    b_eq=np.ones(4),
                )
                self.assertTrue(exact.success)
                np.testing.assert_allclose(weights.sum(1), 1)
                self.assertGreaterEqual(weights.min(), 0)
                self.assertLessEqual((weights * cost).sum(), budget + 1e-9)
                self.assertAlmostEqual((weights * value).sum(), -exact.fun, places=8)

    def test_sparse_groups_keep_reference(self):
        totals = np.full((2, 5, 3), 500.0)
        totals[0, 0, 0] = 0
        np.testing.assert_array_equal(allocate(totals)[:, 0, 2], 1.0)

    def test_coverage_counts_axes_once(self):
        flags = np.zeros(SHAPE, bool)
        flags[0, 1, 1, 1, 1] = flags[2, 1, 1, 1, 1] = True
        self.assertEqual(coverage(flags).reshape(SHAPE)[1, 1, 1, 1, 1], 1)
        flags[1, 2, 1, 1, 1] = True
        self.assertEqual(coverage(flags).reshape(SHAPE)[1, 1, 1, 1, 1], 2)

    def test_cost_matching_does_not_extrapolate(self):
        spend = CAPS + 0.003
        self.assertAlmostEqual(mix(spend, at_reference(spend)), 1.0)
        self.assertIsNone(at_reference(CAPS + 2))


@unittest.skipUnless(
    (DATA / "train.npz").exists() and (DATA / "test.npz").exists(),
    "run prepare.py for data checks",
)
class BenchmarkTests(unittest.TestCase):
    def test_published_operating_point(self):
        train = load("train")
        test = load("test")
        weights = allocate(group_totals(train.totals, train.leaf, 4))[CAPS == 1][0]
        scores = group_totals(test.totals, test.leaf, 4)[:, :, 1:]
        change = 100 * ((weights[:, :, None] * scores).sum((0, 1)) / test.reference - 1)
        np.testing.assert_allclose(change, [0.13704139, 0.95579422], atol=1e-6)

    def test_held_out_records_cannot_change_fit(self):
        train = load("train")
        for bins in (4, 8):
            folds = random_blocks(bins, 31001)
            for held in range(4):
                mask = folds[train.cell] == held
                corrupted = Log(train.cell, train.leaf, train.totals.copy())
                corrupted.totals[mask] = np.nan
                original = fit_excluding(train, folds, held)
                alternate = fit_excluding(corrupted, folds, held)
                for a, b in zip(astuple(original), astuple(alternate), strict=True):
                    np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
