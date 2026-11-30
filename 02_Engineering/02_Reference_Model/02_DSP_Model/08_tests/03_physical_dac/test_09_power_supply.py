"""03-09 tests: DAC supply (AVDD DC, ferrite + capacitor divider, ripple via PSRR, inputs)."""

import unittest
from importlib import import_module

import numpy as np

import params

_dac = import_module("03_physical_dac")
apply_supply_ripple = _dac.apply_supply_ripple
supply_filter_response = _dac.supply_filter_response

FB = dict(ferrite_dcr_ohm=0.10, ferrite_l_h=1e-6, ferrite_z100_ohm=220.0)
CAPS = [(10e-6, 5e-3, 0.5e-9), (100e-9, 20e-3, 0.5e-9)]
BASE = dict(supply_v=3.3, load_a=33e-3, psrr_pct_fsr_per_v=1.0, capacitors=CAPS, **FB)
FS_A = 800e6


class TestPowerSupply(unittest.TestCase):

    def test_avdd_dc_drop(self):
        r = apply_supply_ripple(np.zeros(100), 1.0, FS_A, ripple_v=None, ripple_hz=None, **BASE)
        self.assertAlmostEqual(r["avdd_v"], 3.3 - 33e-3 * 0.10)
        self.assertIsNone(r["error_dbfs"])

    def test_ferrite_impedance_at_100_mhz(self):
        z = _dac._power_supply._ferrite_impedance(np.array([100e6]), 0.0, 1e-6, 220.0)[0]
        self.assertAlmostEqual(abs(z), 220.0, places=6)

    def test_divider_low_and_high_frequency(self):
        h = supply_filter_response(np.array([1.0, 1e6, 10e6]), capacitors=CAPS, **FB)
        self.assertAlmostEqual(abs(h[0]), 1.0, places=3)      # DC passes (only R_dc)
        self.assertLess(abs(h[1]), 0.1)                          # ferrite + 10 uF filter a 1 MHz ripple
        self.assertLess(abs(h[2]), abs(h[1]))

    def test_ripple_tone_matches_psrr(self):
        n = 1 << 16
        fr = 1e6
        r = apply_supply_ripple(np.zeros(n), 1.0, FS_A, ripple_v=0.05, ripple_hz=fr, **BASE)
        h = abs(supply_filter_response(np.array([fr]), capacitors=CAPS, **FB)[0])
        peak = np.max(np.abs(r["signal"]))
        self.assertAlmostEqual(peak, 1.0 / 100 * 2 * 1.0 * 0.05 * h, delta=1e-9)
        self.assertAlmostEqual(r["avdd_ripple_v"], 0.05 * h)

    def test_params_supply_is_valid(self):
        r = apply_supply_ripple(np.zeros(10), 1.0, FS_A, **params.DAC_SUPPLY)
        self.assertTrue(2.7 <= r["avdd_v"] <= 3.6)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            apply_supply_ripple(np.zeros(10), 1.0, FS_A, ripple_v=0.01, ripple_hz=None, **BASE)
        with self.assertRaises(ValueError):
            apply_supply_ripple(np.zeros(10), 1.0, FS_A, ripple_v=None, ripple_hz=None,
                                **dict(BASE, supply_v=2.5))
        with self.assertRaises(ValueError):
            apply_supply_ripple(np.zeros(10), 1.0, FS_A, ripple_v=None, ripple_hz=None, **dict(BASE, capacitors=[]))
        with self.assertRaises(ValueError):
            apply_supply_ripple(np.zeros(10), 1.0, FS_A, ripple_v=None, ripple_hz=None,
                                **dict(BASE, ferrite_l_h=1e-8))


if __name__ == "__main__":
    unittest.main()
