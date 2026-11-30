"""04-05 tests: lossy coaxial cable between back-termination and load."""

import unittest
from importlib import import_module

import numpy as np

mod = import_module("04_analog_output")
apply_coax_cable, cable_response = mod.apply_coax_cable, mod.cable_response

FS_A = 800e6
C = 299_792_458.0
RG58 = (50.0, 0.66, 1.39, 0.021)


class TestCableResponse(unittest.TestCase):

    def test_matched_half_voltage_and_loss(self):
        # matched: H_L = 1/2 exp(-gamma l); 100 m at 5 MHz: 1.39*sqrt(5)+0.021*5 = 3.213 dB
        f = np.array([0.0, 5e6])
        r = cable_response(f, 100.0, *RG58, 50.0, 50.0)
        self.assertAlmostEqual(abs(r["load"][0]), 0.5, places=12)
        self.assertAlmostEqual(-20 * np.log10(abs(r["load"][1]) / 0.5), 3.213, delta=0.001)
        self.assertAlmostEqual(r["loss_db"][1], 3.213, delta=0.001)
        self.assertAlmostEqual(r["delay_s"], 100 / (0.66 * C), places=15)
        self.assertEqual((r["gamma_source"], r["gamma_load"]), (0.0, 0.0))
        # matched input sees Z0: v_in = v_s / 2
        self.assertAlmostEqual(abs(r["input"][1]), 0.5, places=9)

    def test_dc_divider_and_open(self):
        # at DC the lossless line is a wire: R_L / (R_s + R_L)
        r = cable_response(np.array([0.0]), 10.0, *RG58, 50.0, 75.0)
        self.assertAlmostEqual(r["load"][0].real, 75 / 125, places=12)
        self.assertAlmostEqual(r["gamma_load"], 0.2, places=12)
        r_open = cable_response(np.array([0.0]), 10.0, *RG58, 50.0, None)
        self.assertAlmostEqual(abs(r_open["load"][0]), 1.0, places=12)
        self.assertEqual(r_open["gamma_load"], 1.0)


class TestApplyCoax(unittest.TestCase):

    def test_matched_tone_gain_and_delay(self):
        n = 40000
        f0 = 5e6
        x = np.sin(2 * np.pi * f0 / FS_A * np.arange(n))
        r = apply_coax_cable(x, "V", FS_A, 100.0, *RG58, 50.0, 50.0)
        y = r["output"][10000:]
        gain_db = 20 * np.log10(np.std(y) / np.std(x[10000:]))
        self.assertAlmostEqual(gain_db, -6.021 - 3.213, delta=0.02)
        self.assertAlmostEqual(r["delay_s"], 100 / (0.66 * C), places=15)
        self.assertEqual(r["output"].size, n)

    def test_short_cable_close_to_divider(self):
        x = np.sin(2 * np.pi * 1e6 / FS_A * np.arange(20000))
        r = apply_coax_cable(x, "V", FS_A, 0.01, *RG58, 50.0, 50.0)
        np.testing.assert_allclose(r["output"][2000:], 0.5 * x[2000:], atol=1e-3)

    def test_invalid(self):
        x = np.ones(100)
        with self.assertRaises(ValueError):
            apply_coax_cable(x, "A", FS_A, 1.0, *RG58, 50.0, 50.0)
        with self.assertRaises(ValueError):
            apply_coax_cable(x, "V", FS_A, 1.0, 50.0, 1.2, 1.39, 0.021, 50.0, 50.0)
        with self.assertRaises(ValueError):
            apply_coax_cable(x, "V", FS_A, 0.0, *RG58, 50.0, 50.0)


if __name__ == "__main__":
    unittest.main()
