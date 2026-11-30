"""Sweep engine helper tests: coherent test tone, single-tone metrics, series."""

import unittest
from importlib import import_module

import numpy as np

eng = import_module("07_graph_report.05_sweep_engine")
T = import_module("07_graph_report.06_plot_tools")


class TestTone(unittest.TestCase):

    def test_tone_is_coherent_and_odd(self):
        t = eng.tone_source(5e6, -1.0, 1 << 14, 100e6, 12)
        self.assertEqual(t["cycles"] % 2, 1)
        self.assertAlmostEqual(t["frequency"], t["cycles"] * 100e6 / (1 << 14))
        self.assertLessEqual(np.max(np.abs(t["if_samples"])), 1.0)
        # codes are whole LSBs of a 12-bit converter
        codes = t["if_samples"] * 2 ** 11
        np.testing.assert_allclose(codes, np.round(codes), atol=1e-9)

    def test_ideal_12_bit_snr(self):
        # ideal B-bit quantizer, full scale: SNR = 6.02 B + 1.76 = 74.0 dB over Fs/2
        t = eng.tone_source(5e6, 0.0, 1 << 16, 100e6, 12)
        m = eng.tone_metrics(t["if_samples"], 100e6, t["frequency"], 50e6)
        self.assertAlmostEqual(m["snr"], 74.0, delta=0.6)
        self.assertAlmostEqual(m["enob"], 12.0, delta=0.15)

    def test_harmonic_detected(self):
        fs, n = 100e6, 1 << 15
        t = eng.tone_source(3e6, -1.0, n, fs, 16)
        x = t["if_samples"] + 10 ** (-60 / 20) * np.sin(2 * np.pi * 2 * t["cycles"] * np.arange(n) / n)
        m = eng.tone_metrics(x, fs, t["frequency"], fs / 2)
        self.assertAlmostEqual(m["hd"][0], -60 + 1.0, delta=0.3)
        self.assertAlmostEqual(m["sfdr"], 59.0, delta=0.3)
        self.assertAlmostEqual(m["spur_hz"], 2 * t["frequency"], delta=fs / n * 7)


class TestSeries(unittest.TestCase):

    def test_series_key_and_callable(self):
        r = [{"evm": 1.0}, None, {"evm": 3.0}]
        np.testing.assert_array_equal(eng.series(r, "evm"), [1.0, np.nan, 3.0])
        np.testing.assert_array_equal(eng.series(r, lambda m: 2 * m["evm"]), [2.0, np.nan, 6.0])


class TestPlotTools(unittest.TestCase):

    def test_evm_target_from_report_config(self):
        cfg = import_module("07_graph_report.report_config")
        self.assertEqual(T.EVM_TARGET, cfg.EVM_TARGET_PCT)
        self.assertIn(f"{cfg.EVM_TARGET_PCT:.1f} %", T.EVM_LABEL)


if __name__ == "__main__":
    unittest.main()
