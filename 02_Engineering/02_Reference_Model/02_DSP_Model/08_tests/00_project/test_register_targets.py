"""Register targets and DAC profiles in params.py (SYS-012, DSP-007/008/013/015/016, 2026-11-28)."""

import unittest

import params


class TestRegisterTargets(unittest.TestCase):

    def test_quality_targets(self):
        self.assertEqual(params.MER_TARGET_DB, 28.2)
        self.assertAlmostEqual(params.EVM_TARGET_PCT, 3.89, places=2)
        self.assertAlmostEqual(params.EVM_TR_TARGET_PCT, 2.90, places=2)
        self.assertAlmostEqual(params.ACLR_TARGET_DB, 38.2)
        self.assertEqual(params.HW_MER_TARGET_DB, 38.2)

    def test_channel_edge_to_edge(self):
        bw = (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE
        self.assertAlmostEqual(params.RF_CHANNEL_BW_HZ, bw)
        self.assertAlmostEqual(params.RF_CHANNEL_SPACING_HZ, bw)

    def test_waveform(self):
        self.assertEqual(params.RRC_ROLLOFF, 0.15)
        self.assertEqual(params.SAMPLE_RATE, 50_000_000)
        self.assertEqual(params.RRC_SPAN, 152)

    def test_dac_profiles(self):
        self.assertEqual(params.DAC_PROFILE, "AD9744")
        self.assertEqual(params.DAC_BITS, 14)
        p = params.DAC_PROFILES[params.DAC_PROFILE]
        self.assertEqual(params.DAC_BITS, p["bits"])
        self.assertEqual(params.DAC_NSD_DBFS_HZ, p["nsd_dbm_hz"] - params.DAC_FS_SINE_POWER_DBM)
        self.assertEqual(params.DAC_SETTLING_TIME_S, 11e-9)
        self.assertEqual(params.DAC_GLITCH_IMPULSE_VS, 5e-12)
        self.assertLessEqual(params.SAMPLE_RATE, p["fs_max"])

    def test_board_filter(self):
        self.assertEqual(set(params.RECON_LC_VARIANTS), {"Butterworth", "Chebyshev 0.1 dB", "Bessel", "Elliptic 0.1/50"})
        self.assertIn(params.RECON_LC_VARIANT, params.RECON_LC_VARIANTS)
        self.assertEqual(params.RECON_LC["values"], params.RECON_LC_VARIANTS[params.RECON_LC_VARIANT])
        for v in params.RECON_LC_VARIANTS.values():     # every inductor value has 1008CS datasheet data
            params.recon_lc_settings(v)
        self.assertEqual(params.RECON_LC_INDUCTOR_DATA[820], (1.61, 350e6))
        self.assertAlmostEqual(params.RECON_LC_SOURCE_OHM, 2 * 24.9 + 2 * params.TRANSFORMER_DCR_OHM)
        self.assertAlmostEqual(params.OUTPUT_IMPEDANCE_OHM, params.RECON_LC_SOURCE_OHM)

    def test_board_dac_output(self):
        self.assertAlmostEqual(params.DAC_FULL_SCALE_CURRENT_A * 1e3, 20.1, delta=0.01)   # 32 * 1.2 V / 1.91 kohm
        self.assertEqual(params.DAC_IV_TRANSIMPEDANCE_OHM, 24.9)
        lo, hi = params.DAC_OUTPUT_COMPLIANCE_V
        self.assertTrue(lo <= params.DAC_FULL_SCALE_CURRENT_A * params.DAC_IV_TRANSIMPEDANCE_OHM <= hi)
        self.assertEqual(params.DAC_INPUT_FORMAT, "straight binary")
        self.assertEqual((params.TRANSFORMER_LOW_CORNER_HZ, params.TRANSFORMER_HIGH_CORNER_HZ), (5e3, 100e6))


if __name__ == "__main__":
    unittest.main()
