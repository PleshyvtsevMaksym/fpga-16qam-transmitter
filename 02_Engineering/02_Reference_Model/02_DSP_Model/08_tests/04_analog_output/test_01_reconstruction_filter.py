"""04-01 tests: reconstruction filter (gain, cutoff, stopband, causality, inputs)."""

import unittest
from importlib import import_module

import numpy as np

apply_reconstruction_filter = import_module("04_analog_output").apply_reconstruction_filter

FS_A = 800e6
FC = 15e6


def tone_gain_db(filter_args, frequency):
    """Steady-state gain of a coherent tone through the filter, dB."""
    n = np.arange(80000)
    x = np.sin(2 * np.pi * frequency / FS_A * n)
    y = apply_reconstruction_filter(x, "V", FS_A, *filter_args)
    tail = slice(40000, None)
    return 20 * np.log10(np.sqrt(np.mean(y[tail] ** 2)) / np.sqrt(np.mean(x[tail] ** 2)))


def butterworth_db(order, frequency):
    """Exact Butterworth response after the bilinear transform with pre-warped cutoff."""
    omega = np.tan(np.pi * frequency / FS_A) / np.tan(np.pi * FC / FS_A)
    return -10 * np.log10(1 + omega ** (2 * order))


class TestReconstructionFilter(unittest.TestCase):

    def test_butterworth_matches_formula(self):
        for f in (1e6, 5e6, FC, 30e6, 95e6, 105e6):
            self.assertAlmostEqual(tone_gain_db(("butter", 5, FC, None, None), f),
                                   butterworth_db(5, f), delta=0.05)

    def test_cutoff_is_minus_3_db(self):
        self.assertAlmostEqual(tone_gain_db(("butter", 3, FC, None, None), FC), -3.01, delta=0.05)
        self.assertAlmostEqual(tone_gain_db(("bessel", 5, FC, None, None), FC), -3.01, delta=0.05)

    def test_dc_gain_is_one(self):
        x = np.ones(20000)
        for args in (("butter", 5, FC, None, None), ("bessel", 4, FC, None, None),
                     ("cheby1", 5, FC, 0.5, None), ("ellip", 5, FC, 0.5, 60)):
            y = apply_reconstruction_filter(x, "V", FS_A, *args)
            self.assertAlmostEqual(y[-1], 1.0, places=4, msg=args[0])

    def test_chebyshev_and_elliptic_ripple(self):
        for args in (("cheby1", 5, FC, 0.5, None), ("ellip", 5, FC, 0.5, 60)):
            for f in (2e6, 6e6, 10e6, 14e6):
                gain = tone_gain_db(args, f)
                self.assertLessEqual(gain, 0.02, msg=args[0])
                self.assertGreaterEqual(gain, -0.52, msg=args[0])
        self.assertLessEqual(tone_gain_db(("ellip", 5, FC, 0.5, 60), 95e6), -60)

    def test_steeper_types_attenuate_images_more(self):
        image = {t: tone_gain_db(a, 95e6) for t, a in (
            ("bessel", ("bessel", 5, FC, None, None)), ("butter", ("butter", 5, FC, None, None)),
            ("cheby1", ("cheby1", 5, FC, 0.5, None)))}
        self.assertLess(image["butter"], image["bessel"])
        self.assertLess(image["cheby1"], image["butter"])

    def test_bessel_has_flattest_delay(self):
        def delay_spread(args):
            delays = []
            for f in (0.5e6, 5e6, 5.675e6):
                n = np.arange(80000)
                x = np.sin(2 * np.pi * f / FS_A * n)
                y = apply_reconstruction_filter(x, "V", FS_A, *args)[40000:]
                z = x[40000:]
                phase = np.angle(np.sum(y * np.exp(-2j * np.pi * f / FS_A * n[40000:])) /
                                 np.sum(z * np.exp(-2j * np.pi * f / FS_A * n[40000:])))
                delays.append(-phase / (2 * np.pi * f))
            return np.ptp(delays)
        self.assertLess(delay_spread(("bessel", 5, FC, None, None)),
                        delay_spread(("butter", 5, FC, None, None)))

    def test_causal_and_same_length(self):
        x = np.zeros(500)
        x[200] = 1.0
        y = apply_reconstruction_filter(x, "V", FS_A, "butter", 5, FC, None, None)
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(y[:200], 0.0)
        self.assertNotEqual(y[201], 0.0)

    def test_input_not_changed_and_numpy_order(self):
        x = np.random.default_rng(1).normal(size=1000)
        copy = x.copy()
        apply_reconstruction_filter(x, "V", FS_A, "butter", np.int64(5), FC, None, None)
        np.testing.assert_array_equal(x, copy)

    def test_invalid(self):
        good = np.ones(10)
        cases = [
            ((np.ones((2, 2)), FS_A, "butter", 5, FC, None, None), ValueError),
            ((np.array([]), FS_A, "butter", 5, FC, None, None), ValueError),
            (([1.0], FS_A, "butter", 5, FC, None, None), TypeError),
            ((np.ones(3) + 1j, FS_A, "butter", 5, FC, None, None), TypeError),
            ((np.array([1.0, np.nan]), FS_A, "butter", 5, FC, None, None), ValueError),
            ((good, 0.0, "butter", 5, FC, None, None), ValueError),
            ((good, True, "butter", 5, FC, None, None), TypeError),
            ((good, FS_A, "butter", 5, FS_A / 2, None, None), ValueError),
            ((good, FS_A, "cheby2", 5, FC, None, None), ValueError),
            ((good, FS_A, "butter", 0, FC, None, None), ValueError),
            ((good, FS_A, "butter", 2.0, FC, None, None), ValueError),
            ((good, FS_A, "butter", 5, FC, 0.5, None), ValueError),
            ((good, FS_A, "bessel", 5, FC, None, 40), ValueError),
            ((good, FS_A, "cheby1", 5, FC, None, None), ValueError),
            ((good, FS_A, "cheby1", 5, FC, 0.5, 40), ValueError),
            ((good, FS_A, "ellip", 5, FC, 0.5, None), ValueError),
            ((good, FS_A, "ellip", 5, FC, 3, 2), ValueError),
            ((good, FS_A, "ellip", 5, FC, -1, 40), ValueError),
            ((good, FS_A, "ellip", 5, FC, "1", 40), TypeError),
        ]
        for args, error in cases:
            with self.assertRaises(error, msg=str(args[1:])):
                apply_reconstruction_filter(args[0], "V", *args[1:])

    def test_unit_must_be_voltage(self):
        x = np.ones(100)
        with self.assertRaises(ValueError) as error:
            apply_reconstruction_filter(x, "A", FS_A, "butter", 5, FC, None, None)
        self.assertIn("I/V", str(error.exception))
        with self.assertRaises(ValueError):
            apply_reconstruction_filter(x, "mV", FS_A, "butter", 5, FC, None, None)


if __name__ == "__main__":
    unittest.main()
