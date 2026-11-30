"""04-06 tests: transformer (mid-band gain, corners, DC block, formula, inputs)."""

import unittest
from importlib import import_module

import numpy as np

_analog = import_module("04_analog_output")
apply_transformer = _analog.apply_transformer
transformer_response = _analog.transformer_response


def tone_gain_db(fs, f, **kw):
    n = np.arange(int(40 * fs / f) + 20000)
    x = np.sin(2 * np.pi * f / fs * n)
    y = apply_transformer(x, "V", fs, **kw)["output"]
    tail = slice(len(n) // 2, None)
    return 10 * np.log10(np.mean(y[tail] ** 2) / np.mean(x[tail] ** 2))


SWB = dict(turns_ratio=1.0, insertion_loss_db=None, low_corner_hz=5e3, high_corner_hz=100e6)


class TestTransformer(unittest.TestCase):

    def test_mid_band_gain(self):
        self.assertAlmostEqual(tone_gain_db(800e6, 5e6, **SWB), 0.0, delta=0.02)
        self.assertAlmostEqual(tone_gain_db(800e6, 5e6, **dict(SWB, turns_ratio=2.0, insertion_loss_db=1.0)),
                               20 * np.log10(2) - 1.0, delta=0.02)

    def test_corners_are_minus_3_db(self):
        self.assertAlmostEqual(tone_gain_db(800e6, 100e6, **SWB), -3.01, delta=0.1)
        self.assertAlmostEqual(tone_gain_db(1e6, 5e3, **dict(SWB, high_corner_hz=None)), -3.01, delta=0.05)

    def test_dc_is_blocked(self):
        y = apply_transformer(np.full(200000, 0.3), "V", 800e6, **SWB)["output"]
        self.assertLess(abs(y[-1]), 1e-3)

    def test_formula_matches_time_domain(self):
        for f in (5e6, 45e6, 55e6):
            h = abs(transformer_response(np.array([f]), 1.0, None, 5e3, 100e6)[0])
            # bilinear transform, pre-warped at the corner: < 0.1 dB away from the analog formula
            self.assertAlmostEqual(tone_gain_db(800e6, f, **SWB), 20 * np.log10(h), delta=0.1)

    def test_ideal_passes_unchanged(self):
        x = np.random.default_rng(1).standard_normal(1000)
        r = apply_transformer(x, "V", 800e6, 1.0, None, None, None)
        np.testing.assert_allclose(r["output"], x)
        self.assertEqual(r["gain"], 1.0)

    def test_invalid_inputs(self):
        x = np.zeros(10)
        with self.assertRaises(ValueError):
            apply_transformer(x, "A", 800e6, **SWB)
        with self.assertRaises(ValueError):
            apply_transformer(x, "V", 800e6, **dict(SWB, turns_ratio=0.0))
        with self.assertRaises(ValueError):
            apply_transformer(x, "V", 800e6, **dict(SWB, high_corner_hz=500e6))
        with self.assertRaises(ValueError):
            apply_transformer(x, "V", 800e6, **dict(SWB, low_corner_hz=200e6))


if __name__ == "__main__":
    unittest.main()
