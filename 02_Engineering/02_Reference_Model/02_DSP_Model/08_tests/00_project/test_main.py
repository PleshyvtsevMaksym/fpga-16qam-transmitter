"""Project tests: main.py helpers (hardware chain, measurement, sweep, label)."""

from importlib import import_module
import contextlib
import io
import unittest
from unittest import mock

import numpy as np
import matplotlib.pyplot as plt

import main
import params

_pipeline = import_module("06_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline


class TestMainHelpers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ideal = run_ideal_reference_pipeline()
        cls.fpga = run_bit_true_fpga_pipeline()
        cls.dac, cls.analog = main.run_hardware(cls.fpga)

    def test_run_hardware_outputs(self):
        m = params.ANALOG_OVERSAMPLING
        self.assertEqual(self.dac["analog_sampling_rate"], m * params.SAMPLE_RATE)
        self.assertEqual(len(self.analog["output"]), m * len(self.fpga["if_samples"]))
        self.assertEqual(self.dac["full_scale"], self.fpga["full_scale"])
        self.assertEqual(self.analog["unit"], "V")
        self.assertEqual(self.analog["clipped_samples"], 0)

    def test_physical_levels_follow_params(self):
        e = self.dac["electrical"]
        if params.DAC_OUTPUT_TYPE == "current" and params.DAC_IV_TRANSIMPEDANCE_OHM is not None:
            amplitude = params.DAC_FULL_SCALE_CURRENT_A * (1 if params.DAC_CURRENT_MODE == "differential" else 0.5)
            self.assertAlmostEqual(e["full_scale"], abs(params.DAC_IV_TRANSIMPEDANCE_OHM) * amplitude)
        gain = 1.0 if params.OUTPUT_VOLTAGE_GAIN is None else params.OUTPUT_VOLTAGE_GAIN
        if params.LOAD_IMPEDANCE_OHM is not None:
            gain *= params.LOAD_IMPEDANCE_OHM / (params.LOAD_IMPEDANCE_OHM + params.OUTPUT_IMPEDANCE_OHM)
        self.assertAlmostEqual(self.analog["full_scale"], abs(gain) * e["full_scale"])

    def test_glitch_reference_matches_electrical_full_scale(self):
        # The glitch impulse (V*s) is converted with DAC_FULL_SCALE_VOLTAGE; it must be the
        # same voltage the 03-08 output gives at full scale
        self.assertAlmostEqual(self.dac["electrical"]["full_scale"], params.DAC_FULL_SCALE_VOLTAGE)

    def test_unknown_override_is_refused(self):
        with self.assertRaises(KeyError):
            main.run_hardware(self.fpga, dac_nsd=-150)

    def test_current_without_iv_stops_the_chain(self):
        with self.assertRaises(ValueError):
            main.run_hardware(self.fpga, dac_output_type="current", dac_output_full_scale_v=None,
                              dac_output_midscale_v=None, dac_current_mode="differential",
                              dac_full_scale_current_a=20e-3, dac_iv_transimpedance_ohm=None,
                              dac_iv_bias_v=None)

    def test_voltage_dac_gives_same_evm(self):
        dac, analog = main.run_hardware(
            self.fpga, dac_output_type="voltage", dac_output_full_scale_v=0.5,
            dac_output_midscale_v=0.5, dac_current_mode=None, dac_full_scale_current_a=None,
            dac_iv_transimpedance_ohm=None, dac_iv_bias_v=None)
        fs_a = dac["analog_sampling_rate"]
        evm_v = main.measure(analog["output"], self.ideal, fs_a, analog["full_scale"])["evm_percent"]
        evm_i = main.measure(self.analog["output"], self.ideal, fs_a, self.analog["full_scale"])["evm_percent"]
        self.assertAlmostEqual(evm_v, evm_i, places=2)       # DC bias and units do not change EVM

    def test_overrides_change_single_value(self):
        dac, _ = main.run_hardware(self.fpga, dac_settling_time_s=None, dac_nsd_dbfs_hz=None)
        np.testing.assert_array_equal(dac["output"], dac["glitched"])
        np.testing.assert_array_equal(dac["static"], self.dac["static"])

    def test_measure_baseline_evm(self):
        m = main.measure(self.analog["output"], self.ideal, self.dac["analog_sampling_rate"],
                         self.analog["full_scale"])
        # Baseline (span 152, AD9742, 95 ps jitter): far below the 3.9 % target, but not ideal
        self.assertLess(m["evm_percent"], params.EVM_TARGET_PCT)
        self.assertGreater(m["evm_percent"], 0.05)

    def test_evm_sweep_matches_theory(self):
        with mock.patch.object(main, "EVM_NSD_SWEEP", np.array([-150.0, -100.0, -85.0])):
            measured, theory = main.evm_nsd_sweep(self.fpga, self.ideal)
        np.testing.assert_allclose(measured, theory, rtol=0.05)
        self.assertTrue(np.all(np.diff(measured) > 0))

    def test_hardware_label(self):
        label = main.hardware_label()
        for expected in (f"DAC {params.DAC_BITS} bit", "NSD", "glitch", "settling", "filter",
                         "output", "load"):
            self.assertIn(expected, label)


class TestMainRun(unittest.TestCase):

    def test_main_runs_and_makes_all_figures(self):
        flags = {name: True for name in dir(main) if name.startswith("SHOW_")}
        flags["SHOW_EVM_VS_NSD"] = False          # covered by the sweep test, slow
        output = io.StringIO()
        with mock.patch.multiple(main, **flags), mock.patch.object(plt, "show"), \
                mock.patch.object(main, "GENERATE_REPORT", False), contextlib.redirect_stdout(output):
            main.main()
        self.assertEqual(len(plt.get_fignums()), sum(flags.values()))
        self.assertIn("EVM at the transmitter output", output.getvalue())
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
