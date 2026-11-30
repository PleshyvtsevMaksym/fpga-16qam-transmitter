"""Pipeline 05 tests: virtual instruments on Fs and on the analog grid."""

import unittest
from importlib import import_module

import numpy as np

import params

_pipeline = import_module("06_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_measurement_pipeline = _pipeline.run_measurement_pipeline

apply_zero_order_hold = import_module("03_physical_dac").apply_zero_order_hold


SCOPE_OFF = (None, 800e6, 0.8, 8, 1e-3, None, 1)


def measure(samples, reference, fs):
    return run_measurement_pipeline(samples, reference, fs, params.IF_FREQUENCY,
                                    params.SYMBOL_RATE, params.RRC_ROLLOFF, params.RRC_SPAN,
                                    params.SPECTRUM_RBW_HZ, 0.4, params.RF_CHANNEL_BW_HZ,
                                    params.RF_CHANNEL_SPACING_HZ, [2, 3], 1e6, 50.0, *SCOPE_OFF)


class TestMeasurementPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.r = run_ideal_reference_pipeline()
        cls.ref = cls.r["normalized_symbols"]
        cls.at_fs = measure(cls.r["if_samples"], cls.ref, params.SAMPLE_RATE)

    def test_keys_and_shapes(self):
        m = self.at_fs
        self.assertEqual(set(m), {"frequencies", "psd_dbfs_hz", "symbols", "sync", "evm_percent", "rf", "scope"})
        self.assertEqual(len(m["frequencies"]), len(m["psd_dbfs_hz"]))
        self.assertEqual(m["symbols"].shape, self.ref.shape)
        self.assertAlmostEqual(m["frequencies"][-1], params.SAMPLE_RATE / 2)

    def test_ideal_evm_is_rrc_floor(self):
        # Span 152 (Annex A): truncation ISI of the RRC pair is almost gone (was 1.58 % at span 8)
        self.assertLess(self.at_fs["evm_percent"], 0.05)
        self.assertEqual(self.at_fs["sync"]["delay_samples"], len(self.r["rrc_coefficients"]) - 1)

    def test_analog_grid_gives_same_evm(self):
        m = params.ANALOG_OVERSAMPLING
        held = apply_zero_order_hold(self.r["if_samples"], m)
        result = measure(held, self.ref, m * params.SAMPLE_RATE)
        # Only the ZOH sinc tilt over the channel is added (VSA does not equalise): well below 0.5 %
        self.assertLess(result["evm_percent"], 0.5)
        self.assertAlmostEqual(result["frequencies"][-1], m * params.SAMPLE_RATE / 2)
        # ZOH delays by half a DAC period = M/2 analog samples
        expected = m * (len(self.r["rrc_coefficients"]) - 1) + m // 2
        self.assertLessEqual(abs(result["sync"]["delay_samples"] - expected), 1)

    def test_psd_peak_at_carrier(self):
        f, psd = self.at_fs["frequencies"], self.at_fs["psd_dbfs_hz"]
        self.assertLess(abs(f[np.argmax(psd)] - params.IF_FREQUENCY),
                        (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE / 2)

    def test_rf_metrics_of_ideal_signal(self):
        rf = self.at_fs["rf"]
        # Ideal RRC signal, channels edge to edge (DSP-007): both sides far above the 38.2 dB target.
        # Not compared with each other: at this level the finite PRBS record makes the skirts unequal.
        self.assertGreater(min(rf["aclr_lower"], rf["aclr_upper"]), params.ACLR_TARGET_DB + 10)
        # dBm = dBFS + 10 log10(0.4^2 / (2 * 50) / 1 mW)
        self.assertAlmostEqual(rf["channel_power_dbm"] - rf["channel_power_dbfs"],
                               10 * np.log10(0.4 ** 2 / 100 / 1e-3), places=9)
        np.testing.assert_allclose(rf["psd_dbm_hz"] - self.at_fs["psd_dbfs_hz"],
                                   10 * np.log10(0.4 ** 2 / 100 / 1e-3))
        self.assertEqual(set(rf["harmonics"]), {2, 3})
        self.assertGreater(rf["spurious"]["sfdr_db"], 30)

    def test_no_load_gives_no_dbm(self):
        r = run_measurement_pipeline(self.r["if_samples"], self.ref, params.SAMPLE_RATE,
                                     params.IF_FREQUENCY, params.SYMBOL_RATE, params.RRC_ROLLOFF,
                                     params.RRC_SPAN, params.SPECTRUM_RBW_HZ, 0.4,
                                     params.RF_CHANNEL_BW_HZ, params.RF_CHANNEL_SPACING_HZ,
                                     [2, 3], 1e6, None, *SCOPE_OFF)
        self.assertIsNone(r["rf"]["channel_power_dbm"])
        self.assertIsNone(r["rf"]["psd_dbm_hz"])

    def test_scope_on_analog_grid(self):
        m = params.ANALOG_OVERSAMPLING
        held = apply_zero_order_hold(self.r["if_samples"], m)
        r = run_measurement_pipeline(held, self.ref, m * params.SAMPLE_RATE, params.IF_FREQUENCY,
                                     params.SYMBOL_RATE, params.RRC_ROLLOFF, params.RRC_SPAN,
                                     params.SPECTRUM_RBW_HZ, 0.4, params.RF_CHANNEL_BW_HZ,
                                     params.RF_CHANNEL_SPACING_HZ, [2, 3], 1e6, 50.0,
                                     200e6, 400e6, 0.8, 8, 0.0, 60000, 1)   # 150 us: past the 76 us RRC delay
        scope = r["scope"]
        self.assertEqual(scope["voltage"].size, 60000)
        self.assertEqual(scope["sampling_rate"], 400e6)
        step = int(m * params.SAMPLE_RATE / 400e6)
        self.assertAlmostEqual(scope["metrics"]["vrms"], np.std(held[:60000 * step:step]), delta=0.01)
        self.assertIsNone(self.at_fs["scope"])

    def test_non_integer_samples_per_symbol(self):
        with self.assertRaises(ValueError):
            measure(self.r["if_samples"], self.ref, 100.5e6)


if __name__ == "__main__":
    unittest.main()
