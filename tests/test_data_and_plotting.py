"""Regression checks for noise forwarding and saved-data plot metadata."""

from contextlib import ExitStack
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_multi_estimator import acquisition, config, estimator, load_module

with patch.dict(sys.modules, {"config": config, "data_acquisition": acquisition,
                              "coulomb_estimator": estimator}):
    plotter = load_module("_multi_test_plotter", "plotter.py")


class TestDataAndPlotting(unittest.TestCase):
    def test_requested_noise_reaches_noise_addition(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(acquisition, "sample_parameters",
                                return_value=(np.ones(1), np.ones((1, 3)) / 2)))
            stack.enter_context(patch.object(acquisition, "integration_mode", "fast"))
            stack.enter_context(patch.object(acquisition, "local_averages_fast",
                                return_value=2.0))
            stack.enter_context(patch.object(acquisition, "test_data", return_value=0))
            noise = stack.enter_context(patch.object(acquisition, "normal_noise",
                                side_effect=lambda data, sigma: data + sigma))
            _, _, omega = acquisition.generate_probe_points(
                [1, 1, 1], [1, 2], [1, 1, 1], 0.125, compl_rate=False)
        self.assertEqual(noise.call_args.args[1], 0.125)
        np.testing.assert_allclose(omega, 2.125)

    def test_generated_sample_names_match_loader_convention(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(plotter, "__file__", str(Path(tmp) / "plotter.py")), \
                 patch.object(plotter, "multi_filename", "multi2_data_m5.pkl"), \
                 patch.object(plotter, "generate_probe_points",
                              return_value=(np.ones(2), np.zeros((2, 3)), np.zeros((5, 5, 5)))):
                plotter.generate_iid_data(num_samples=1, sigma=0.25)
            saved = Path(tmp) / "data" / "multi2_data_m5_v01.pkl"
            self.assertTrue(saved.is_file())
            with saved.open("rb") as f:
                self.assertEqual(pickle.load(f)["Noise_std"], 0.25)

    def test_loaded_convergence_plot_uses_recorded_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            with (root / "data" / "example.pkl").open("wb") as f:
                pickle.dump(dict(charge=np.ones(1), position=np.zeros((1, 3)),
                                 local_averages=np.zeros((5, 5, 5)), Noise_std=1e-3), f)
            with ExitStack() as stack:
                for name, value in dict(__file__=str(root / "plotter.py"),
                                        multi_filename="example.pkl", los="0").items():
                    stack.enter_context(patch.object(plotter, name, value))
                stack.enter_context(patch.object(plotter, "solve_multi_coulomb",
                                    return_value=(None, None, np.array([0.1]),
                                                  np.array([0.2]), 1)))
                plots = stack.enter_context(patch.object(plotter, "plt"))
                plotter.plot_convergence([5, 5, 5], sigma=1e-6)
                self.assertIn("0.001", plots.title.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
