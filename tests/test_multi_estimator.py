"""Regression tests for multi-centre error tracking and truth independence."""

import importlib.util
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MULTI = REPO / "multi_coulomb"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, MULTI / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Isolate the application's bare imports from the single-centre modules.
config = load_module("_multi_test_config", "config.py")
with patch.object(sys, "path", [str(REPO), *sys.path]):
    with patch.dict(sys.modules, {"config": config}):
        acquisition = load_module("_multi_test_acquisition", "data_acquisition.py")
        with patch.dict(sys.modules, {"data_acquisition": acquisition}):
            estimator = load_module("_multi_under_test", "coulomb_estimator.py")


class TestMultiEstimator(unittest.TestCase):
    def setUp(self):
        self.omega = np.zeros((5, 5, 5))
        self.omega[1, 1, 1] = 2.0
        self.omega[3, 3, 3] = 1.0
        self.positions = np.array([[0.69, 0.70, 0.72], [0.29, 0.31, 0.32]])
        self.charges = np.array([1.8, 1.2])

    def run_solver(self, positions, charges, metrics=True, steps=2):
        """Exercise the real solver loop with deterministic, inexpensive kernels."""
        settings = dict(domain_size=np.ones(3), m_discrete=np.array([5, 5, 5]),
                        num_coulomb=2, box_size1=1, box_size2=1,
                        max_approx_step=steps, prec_step=1e-12, real_opt=metrics)

        def charge_estimate(omega, y_est, scale, box_size):
            return 1.0 + y_est[:, 0]

        def refine_positions(num_coulomb, max_dist_idx, idx_global, omega,
                             y_est, lam_est, scale, dim, weight):
            # Deliberately order-dependent, like successive in-place updates.
            y_est[0] += 0.01
            y_est[1] += 0.02 * y_est[0]
            return y_est

        probes = (np.zeros((2, 3), dtype=np.int32),
                  np.zeros((2, 4, 3), dtype=np.int32),
                  np.zeros(2, dtype=np.int32))
        with ExitStack() as stack:
            for name, value in settings.items():
                stack.enter_context(patch.object(estimator, name, value))
            stack.enter_context(patch.object(estimator, "rough_lambda_estimate",
                                            side_effect=charge_estimate))
            stack.enter_context(patch.object(estimator, "define_local_positions",
                                            return_value=probes))
            stack.enter_context(patch.object(estimator, "solve_isolated_positions",
                                            side_effect=refine_positions))
            return estimator.solve_multi_coulomb(self.omega, charges, positions,
                                                 compl_rate=False)

    def test_estimates_do_not_depend_on_truth_or_error_tracking(self):
        baseline = self.run_solver(self.positions, self.charges)
        changed_truth = self.run_solver(self.positions[::-1] + 3.0,
                                        self.charges[::-1] + 10.0)
        without_metrics = self.run_solver(self.positions[::-1] + 7.0,
                                          self.charges[::-1] + 20.0, metrics=False)
        for result in (changed_truth, without_metrics):
            np.testing.assert_array_equal(result[0], baseline[0])
            np.testing.assert_array_equal(result[1], baseline[1])
            self.assertEqual(result[4], baseline[4])

    def test_errors_are_invariant_under_truth_relabeling(self):
        original = self.run_solver(self.positions, self.charges)
        relabeled = self.run_solver(self.positions[::-1], self.charges[::-1])
        for before, after in zip(original[:4], relabeled[:4]):
            np.testing.assert_allclose(before, after)

    def test_one_step_errors_describe_returned_estimates(self):
        lam_est, y_est, error_y, error_lam, it = self.run_solver(
            self.positions, self.charges, steps=1)
        self.assertEqual(it, 1)
        # The first true position is near the second detected centre.
        permutation = np.array([1, 0])
        self.assertAlmostEqual(error_y[it - 1],
                               np.linalg.norm(self.positions - y_est[permutation]))
        self.assertAlmostEqual(error_lam[it - 1],
                               np.linalg.norm(self.charges - lam_est[permutation]))


if __name__ == "__main__":
    unittest.main()
