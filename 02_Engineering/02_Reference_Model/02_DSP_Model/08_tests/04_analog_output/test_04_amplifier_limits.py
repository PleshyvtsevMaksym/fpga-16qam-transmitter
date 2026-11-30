"""04-04 tests: amplifier bandwidth, slew rate and current limit."""

import unittest
from importlib import import_module

import numpy as np

apply_amplifier_limits = import_module("04_analog_output").apply_amplifier_limits

FS_A = 800e6


def tone(f, amp=1.0, n=80000):
    return amp * np.sin(2 * np.pi * f / FS_A * np.arange(n))


class TestAmplifierLimits(unittest.TestCase):

    def test_all_off_is_identity(self):
        x = tone(5e6)
        r = apply_amplifier_limits(x, "V", FS_A, None, None, None, None)
        np.testing.assert_array_equal(r["output"], x)
        self.assertIsNot(r["output"], x)
        self.assertEqual((r["slew_limited_samples"], r["current_limited_samples"]), (0, 0))

    def test_bandwidth_minus_3db_at_cutoff(self):
        x = tone(20e6)
        y = apply_amplifier_limits(x, "V", FS_A, 20e6, None, None, None)["output"]
        gain = np.std(y[20000:]) / np.std(x[20000:])
        self.assertAlmostEqual(20 * np.log10(gain), -3.01, delta=0.05)

    def test_slew_rate_limits_steps(self):
        # 1 V at 5 MHz needs 2 pi f A = 31.4 V/us; 10 V/us must limit it
        x = tone(5e6)
        r = apply_amplifier_limits(x, "V", FS_A, None, 10e6, None, None)
        self.assertLessEqual(np.max(np.abs(np.diff(r["output"]))), 10e6 / FS_A * (1 + 1e-12))
        self.assertGreater(r["slew_limited_samples"], 0)
        r2 = apply_amplifier_limits(x, "V", FS_A, None, 100e6, None, None)
        self.assertEqual(r2["slew_limited_samples"], 0)
        np.testing.assert_array_equal(r2["output"], x)

    def test_current_limit_clips(self):
        # 10 mA into 100 ohm -> 1 V; tone 2 V peak is clipped at +-1 V
        x = tone(5e6, 2.0)
        r = apply_amplifier_limits(x, "V", FS_A, None, None, 10e-3, 100.0)
        self.assertAlmostEqual(np.max(np.abs(r["output"])), 1.0, places=12)
        self.assertEqual(r["current_limited_samples"], int(np.count_nonzero(np.abs(x) > 1.0)))
        r_open = apply_amplifier_limits(x, "V", FS_A, None, None, 10e-3, None)
        np.testing.assert_array_equal(r_open["output"], x)

    def test_invalid(self):
        x = tone(5e6, n=100)
        with self.assertRaises(ValueError):
            apply_amplifier_limits(x, "A", FS_A, None, None, None, None)
        with self.assertRaises(ValueError):
            apply_amplifier_limits(x, "V", FS_A, FS_A / 2, None, None, None)
        for bad in (0.0, -1.0):
            with self.assertRaises(ValueError):
                apply_amplifier_limits(x, "V", FS_A, None, bad, None, None)


if __name__ == "__main__":
    unittest.main()
