"""Pipeline 04 tests: DAC electrical output -> filter -> output stage -> amplifier noise -> load voltage."""

from importlib import import_module
import inspect
import unittest

import numpy as np

_pipeline = import_module("06_pipeline")
run_analog_output_pipeline = _pipeline.run_analog_output_pipeline
_analog = import_module("04_analog_output")
convert_dac_output = import_module("03_physical_dac").convert_dac_output

FS_A = 800e6
FILTER = dict(filter_lc=None, transformer_turns_ratio=None, transformer_insertion_loss_db=None,
              transformer_low_corner_hz=None, transformer_high_corner_hz=None, filter_type="butter", filter_order=5, filter_cutoff_hz=15e6,
              filter_ripple_db=None, filter_stopband_db=None)
NO_LIMITS_NO_CABLE = dict(amp_bandwidth_hz=None, amp_slew_rate_v_per_s=None, amp_current_limit_a=None,
                          cable_length_m=None, cable_impedance_ohm=50.0, cable_velocity_factor=0.66,
                          cable_loss_db_100m_sqrt_mhz=1.39, cable_loss_db_100m_per_mhz=0.021)
NOISE_OFF = dict(opamp_voltage_noise_v_rthz=None, opamp_current_noise_a_rthz=None,
                 source_resistance_ohm=25.0, temperature_k=290.0, noise_seed=1, **NO_LIMITS_NO_CABLE)
NOISE_ON = dict(NOISE_OFF, opamp_voltage_noise_v_rthz=4e-9, opamp_current_noise_a_rthz=2.5e-12)
STAGE = dict(NOISE_OFF, buffer_enabled=True, voltage_gain=2.0, voltage_min_v=-2.5,
             voltage_max_v=2.5, output_impedance_ohm=50.0, load_impedance_ohm=50.0)
BYPASS = dict(FILTER, **NOISE_OFF, filter_type=None, buffer_enabled=False, voltage_gain=None,
              voltage_min_v=None, voltage_max_v=None, output_impedance_ohm=0.0,
              load_impedance_ohm=None)
E_IN = np.sqrt(16e-18 + (2.5e-12 * 25) ** 2 + 4 * 1.380649e-23 * 290 * 25)   # 4.05 nV/rtHz
X = 0.4 * np.sin(2 * np.pi * 5e6 / FS_A * np.arange(8000))


def electrical(samples, unit="V", full_scale=0.5, dc=0.0):
    return {"signal": samples, "unit": unit, "full_scale": full_scale, "dc_level": dc}


class TestAnalogOutputPipeline(unittest.TestCase):

    def test_bypass_is_copy(self):
        r = run_analog_output_pipeline(electrical(X), FS_A, **BYPASS)
        np.testing.assert_array_equal(r["output"], X)
        self.assertIsNot(r["output"], X)
        self.assertEqual(r["gain"], 1.0)
        self.assertEqual(r["full_scale"], 0.5)

    def test_blocks_in_order(self):
        r = run_analog_output_pipeline(electrical(X), FS_A, **FILTER, **STAGE)
        filtered = _analog.apply_reconstruction_filter(X, "V", FS_A, "butter", 5, 15e6, None, None)
        np.testing.assert_allclose(r["filtered"], filtered)
        stage = _analog.apply_output_stage(filtered, "V", True, 2.0, -2.5, 2.5, 50.0, 50.0)
        np.testing.assert_allclose(r["output"], stage["output"])
        np.testing.assert_allclose(r["source"], stage["source"])
        self.assertAlmostEqual(r["gain"], 1.0)               # 2 x 50/(50+50)
        self.assertAlmostEqual(r["full_scale"], 0.5)
        self.assertEqual(r["unit"], "V")

    def test_dc_level_follows_gain(self):
        r = run_analog_output_pipeline(electrical(X + 0.25, dc=0.25), FS_A, **FILTER, **STAGE)
        self.assertAlmostEqual(r["dc_level"], 0.25)
        self.assertAlmostEqual(np.mean(r["output"][4000:]), 0.25, places=3)

    def test_current_is_refused(self):
        e = convert_dac_output(X, 1.0, "current", None, None, "differential", 20e-3, None, None)
        for args in (dict(FILTER, **STAGE), BYPASS):
            with self.assertRaises(ValueError):
                run_analog_output_pipeline(e, FS_A, **args)

    def test_amplifier_noise_on_load(self):
        # Non-inverting G = 2: noise gain 2, divider 0.5 -> e_out = e_in
        r = run_analog_output_pipeline(electrical(X), FS_A, **FILTER, **dict(STAGE, **NOISE_ON))
        self.assertAlmostEqual(r["noise_density"], E_IN, delta=1e-15)
        self.assertAlmostEqual(r["noise_rms"], E_IN * np.sqrt(FS_A / 2), delta=1e-12)
        noise = r["output"] - r["load_clean"]
        self.assertAlmostEqual(np.std(noise) / r["noise_rms"], 1.0, delta=0.05)
        self.assertEqual(r["full_scale"], 0.5)             # 0 dBFS reference unchanged

    def test_noise_gain_buffer_and_inverting(self):
        buffer = dict(STAGE, **NOISE_ON, voltage_gain=None)          # buffer only: 1 x 0.5
        r = run_analog_output_pipeline(electrical(X), FS_A, **FILTER, **buffer)
        self.assertAlmostEqual(r["noise_density"], 0.5 * E_IN, delta=1e-15)
        inverting = dict(STAGE, **NOISE_ON, voltage_gain=-2.0)       # 1 + |G| = 3, x 0.5
        r = run_analog_output_pipeline(electrical(X), FS_A, **FILTER, **inverting)
        self.assertAlmostEqual(r["noise_density"], 1.5 * E_IN, delta=1e-15)

    def test_no_amplifier_no_noise(self):
        r = run_analog_output_pipeline(electrical(X), FS_A, **dict(BYPASS, **NOISE_ON))
        np.testing.assert_array_equal(r["output"], X)
        self.assertEqual(r["noise_rms"], 0.0)

    def test_invalid(self):
        for e, fs in ((electrical(np.ones((2, 2))), 1.0), (electrical(np.array([])), 1.0),
                      ({"signal": X}, FS_A), (X, FS_A), (electrical(X), 0.0),
                      (electrical(X), np.nan)):
            with self.assertRaises(ValueError):
                run_analog_output_pipeline(e, fs, **BYPASS)

    def test_no_default_arguments(self):
        signature = inspect.signature(run_analog_output_pipeline)
        self.assertTrue(all(p.default is inspect.Parameter.empty
                            for p in signature.parameters.values()))


    def test_matched_cable_and_new_planes(self):
        # 100 m matched RG-58 at 5 MHz: half voltage and 3.213 dB line loss on the load
        r0 = run_analog_output_pipeline(electrical(X), FS_A, **dict(FILTER, **STAGE))
        r = run_analog_output_pipeline(electrical(X), FS_A, **{**FILTER, **STAGE, "cable_length_m": 100.0})
        loss = 20 * np.log10(np.std(r["load_clean"][4000:]) / np.std(r0["load_clean"][4000:]))
        self.assertAlmostEqual(loss, -3.213, delta=0.05)
        self.assertGreater(r["cable_delay_s"], 500e-9)
        np.testing.assert_allclose(r["amplifier"], r0["amplifier"])
        self.assertEqual(r["cable_input"].size, X.size)

    def test_amplifier_limits_wired(self):
        r = run_analog_output_pipeline(electrical(X), FS_A, **{**FILTER, **STAGE, "amp_current_limit_a": 1e-3})
        self.assertGreater(r["current_limited_samples"], 0)
        self.assertLessEqual(np.max(np.abs(r["amplifier"])), 1e-3 * 100.0 + 1e-12)


if __name__ == "__main__":
    unittest.main()
