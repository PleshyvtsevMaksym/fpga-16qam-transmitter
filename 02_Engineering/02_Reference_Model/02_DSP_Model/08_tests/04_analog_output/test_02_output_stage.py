"""04-02 tests: output stage (buffer, gain, clipping, output / load impedance)."""

import inspect
import unittest
from importlib import import_module

import numpy as np

apply_output_stage = import_module("04_analog_output").apply_output_stage

X = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def stage(buffer, gain, vmin, vmax, rout, rload, x=X):
    return apply_output_stage(x, "V", buffer, gain, vmin, vmax, rout, rload)


class TestOutputStage(unittest.TestCase):

    def test_bypass_high_z_is_identity(self):
        r = stage(False, None, None, None, 0.0, None)
        np.testing.assert_array_equal(r["output"], X)
        self.assertEqual((r["gain"], r["divider"], r["clipped_samples"]), (1.0, 1.0, 0))
        self.assertIsNone(r["load_current"])

    def test_back_terminated_50_ohm_halves_voltage(self):
        r = stage(True, None, None, None, 50.0, 50.0)
        np.testing.assert_allclose(r["output"], X / 2)
        self.assertAlmostEqual(r["gain"], 0.5)
        self.assertAlmostEqual(20 * np.log10(r["gain"]), -6.02, places=2)
        np.testing.assert_allclose(r["load_current"], X / 2 / 50.0)

    def test_gain_and_divider_by_hand(self):
        r = stage(True, 4.0, None, None, 10.0, 40.0)
        np.testing.assert_allclose(r["source"], 4 * X)
        np.testing.assert_allclose(r["output"], 4 * X * 40 / 50)
        self.assertAlmostEqual(r["gain"], 3.2)

    def test_inverting_gain(self):
        r = stage(False, -2.0, None, None, 0.0, None)
        np.testing.assert_allclose(r["output"], -2 * X)

    def test_clipping_at_rails_before_divider(self):
        r = stage(True, 3.0, -2.0, 2.5, 50.0, 50.0)
        np.testing.assert_allclose(r["source"], [-2.0, -1.5, 0.0, 1.5, 2.5])
        np.testing.assert_allclose(r["output"], [-1.0, -0.75, 0.0, 0.75, 1.25])
        self.assertEqual(r["clipped_samples"], 2)

    def test_no_clipping_inside_rails_is_linear(self):
        x = 0.3 * np.sin(np.linspace(0, 20, 500))
        r = stage(True, 2.0, -2.5, 2.5, 50.0, 50.0, x)
        self.assertEqual(r["clipped_samples"], 0)
        np.testing.assert_allclose(r["output"], x)

    def test_dc_passes(self):
        r = stage(True, 2.0, None, None, 0.0, None, X + 0.25)
        self.assertAlmostEqual(np.mean(r["output"]), 0.5)

    def test_input_not_changed(self):
        x = X.copy()
        stage(True, 3.0, -2.0, 2.0, 50.0, 50.0, x)
        np.testing.assert_array_equal(x, X)

    def test_no_default_arguments(self):
        signature = inspect.signature(apply_output_stage)
        self.assertTrue(all(p.default is inspect.Parameter.empty
                            for p in signature.parameters.values()))

    def test_invalid(self):
        cases = [
            ((np.ones((2, 2)), "V", True, 1.0, None, None, 50.0, 50.0), ValueError),
            ((np.array([]), "V", True, 1.0, None, None, 50.0, 50.0), ValueError),
            (([1.0], "V", True, 1.0, None, None, 50.0, 50.0), TypeError),
            ((X + 1j, "V", True, 1.0, None, None, 50.0, 50.0), TypeError),
            ((np.array([np.inf]), "V", True, 1.0, None, None, 50.0, 50.0), ValueError),
            ((X, "A", True, 1.0, None, None, 50.0, 50.0), ValueError),
            ((X, "V", 1, 1.0, None, None, 50.0, 50.0), TypeError),
            ((X, "V", True, 0.0, None, None, 50.0, 50.0), ValueError),
            ((X, "V", True, "2", None, None, 50.0, 50.0), TypeError),
            ((X, "V", True, 1.0, -1.0, None, 50.0, 50.0), ValueError),
            ((X, "V", True, 1.0, 1.0, -1.0, 50.0, 50.0), ValueError),
            ((X, "V", False, None, -1.0, 1.0, 50.0, 50.0), ValueError),
            ((X, "V", True, 1.0, None, None, -1.0, 50.0), ValueError),
            ((X, "V", True, 1.0, None, None, 50.0, 0.0), ValueError),
            ((X, "V", True, 1.0, None, None, None, 50.0), TypeError),
        ]
        for args, error in cases:
            with self.assertRaises(error, msg=str(args[1:])):
                apply_output_stage(*args)


if __name__ == "__main__":
    unittest.main()
