"""05-03 RF metrics tests on synthetic PSDs with hand-calculated levels."""

from importlib import import_module
import inspect
import unittest

import numpy as np

_rf = import_module("05_measurement_instruments")
band_power_db = _rf.band_power_db
dbfs_to_dbm = _rf.dbfs_to_dbm
compute_aclr = _rf.compute_aclr
compute_harmonics = _rf.compute_harmonics
compute_spurious = _rf.compute_spurious

DF = 1e3
F = np.arange(0, 50e6 + DF, DF)                 # 0 ... 50 MHz, 1 kHz bins
FC, BW, SPACING = 5e6, 1.35e6, 1.5e6


def psd_with(floor, bands):
    """Flat floor (dB/Hz) plus flat bands {(low, high): level}."""
    psd = np.full(F.size, float(floor))
    for (low, high), level in bands.items():
        psd[(F >= low) & (F <= high)] = level
    return psd


CHANNEL = (FC - BW / 2, FC + BW / 2)


class TestBandPower(unittest.TestCase):

    def test_flat_band(self):
        # -100 dB/Hz over 1 MHz (1001 bins of 1 kHz) = -100 + 10 log10(1.001e6)
        psd = np.full(F.size, -100.0)
        self.assertAlmostEqual(band_power_db(F, psd, 10e6, 11e6), -100 + 10 * np.log10(1.001e6), places=9)

    def test_empty_band_and_invalid(self):
        psd = np.zeros(F.size)
        self.assertEqual(band_power_db(F, psd, 60e6, 61e6), -np.inf)
        with self.assertRaises(ValueError):
            band_power_db(F, psd, 2e6, 1e6)
        with self.assertRaises(ValueError):
            band_power_db(F[::-1].copy(), psd, 1e6, 2e6)
        with self.assertRaises(ValueError):
            band_power_db(F, psd[:-1], 1e6, 2e6)


class TestDbm(unittest.TestCase):

    def test_full_scale_sine(self):
        # 1 V peak into 50 ohm = 10 mW = +10 dBm; 0.25 V into 50 ohm = 0.625 mW = -2.04 dBm
        self.assertAlmostEqual(dbfs_to_dbm(0.0, 1.0, 50.0), 10.0, places=9)
        self.assertAlmostEqual(dbfs_to_dbm(-3.0, 0.25, 50.0), -3 + 10 * np.log10(0.625), places=9)
        np.testing.assert_allclose(dbfs_to_dbm(np.array([-150.0, -100.0]), 1.0, 50.0), [-140.0, -90.0])

    def test_invalid(self):
        for fs, r in ((0.0, 50.0), (1.0, 0.0), (np.nan, 50.0), (1.0, -50.0)):
            with self.assertRaises(ValueError):
                dbfs_to_dbm(0.0, fs, r)


class TestAclr(unittest.TestCase):

    def test_hand_calculation(self):
        lower = (FC - SPACING - BW / 2, FC - SPACING + BW / 2)
        upper = (FC + SPACING - BW / 2, FC + SPACING + BW / 2)
        psd = psd_with(-200, {lower: -150, upper: -140, CHANNEL: -100})
        r = compute_aclr(F, psd, FC, BW, SPACING)
        self.assertAlmostEqual(r["aclr_lower"], 50.0, delta=0.05)
        self.assertAlmostEqual(r["aclr_upper"], 40.0, delta=0.05)
        self.assertAlmostEqual(r["channel_power"], -100 + 10 * np.log10(BW), delta=0.05)

    def test_invalid(self):
        psd = psd_with(-200, {CHANNEL: -100})
        with self.assertRaises(ValueError):
            compute_aclr(F, psd, FC, BW, BW / 2)          # spacing below bandwidth
        with self.assertRaises(ValueError):
            compute_aclr(F, psd, 1e6, BW, SPACING)        # lower channel below 0 Hz
        with self.assertRaises(ValueError):
            compute_aclr(F, psd, FC, -BW, SPACING)


class TestHarmonics(unittest.TestCase):

    def test_widened_bands(self):
        # HD2 band 2x wider at -110 dB/Hz: -10 dB density + 3 dB width = -7 dBc
        hd2 = (2 * (FC - BW / 2), 2 * (FC + BW / 2))
        hd3 = (3 * (FC - BW / 2), 3 * (FC + BW / 2))
        psd = psd_with(-250, {CHANNEL: -100, hd2: -110, hd3: -130})
        r = compute_harmonics(F, psd, FC, BW, [2, 3, 20])
        self.assertAlmostEqual(r[2], -10 + 10 * np.log10(2), delta=0.05)
        self.assertAlmostEqual(r[3], -30 + 10 * np.log10(3), delta=0.05)
        self.assertIsNone(r[20])                           # 100 MHz above the span

    def test_invalid_orders(self):
        psd = psd_with(-200, {CHANNEL: -100})
        for orders in ([], [1], [2.0], "2", [True]):
            with self.assertRaises(ValueError):
                compute_harmonics(F, psd, FC, BW, orders)


class TestSpurious(unittest.TestCase):

    def test_finds_tone(self):
        # Tone of 10 bins at -120 dB/Hz at 30 MHz: 10 kHz -> -80 dB vs channel -100 + 61.3 dB
        psd = psd_with(-250, {CHANNEL: -100, (30e6, 30e6 + 9e3): -120})
        r = compute_spurious(F, psd, FC, BW, 1e6)
        expected = (-120 + 10 * np.log10(10e3)) - (-100 + 10 * np.log10(BW))
        self.assertAlmostEqual(r["worst_dbc"], expected, delta=0.05)
        self.assertAlmostEqual(r["sfdr_db"], -expected, delta=0.05)
        self.assertLess(abs(r["frequency"] - 30e6), BW / 2)

    def test_out_of_band_domain_and_dc_excluded(self):
        skirt = (FC + BW / 2, FC + 2.4 * BW)             # signal skirt inside fc +- 2.5 BW
        psd = psd_with(-250, {CHANNEL: -100, skirt: -110, (0, 5e3): -90, (40e6, 40e6 + 9e3): -150})
        r = compute_spurious(F, psd, FC, BW, 1e6)
        self.assertLess(abs(r["frequency"] - 40e6), BW / 2)

    def test_invalid(self):
        psd = psd_with(-200, {CHANNEL: -100})
        with self.assertRaises(ValueError):
            compute_spurious(F, psd, FC, BW, -1.0)
        with self.assertRaises(ValueError):
            compute_spurious(F, psd, 25e6, 20e6, 0.0)   # nothing left to search


class TestNoDefaults(unittest.TestCase):

    def test_no_default_arguments(self):
        for function in (band_power_db, dbfs_to_dbm, compute_aclr, compute_harmonics, compute_spurious):
            signature = inspect.signature(function)
            self.assertTrue(all(p.default is inspect.Parameter.empty
                                for p in signature.parameters.values()), function.__name__)


if __name__ == "__main__":
    unittest.main()
