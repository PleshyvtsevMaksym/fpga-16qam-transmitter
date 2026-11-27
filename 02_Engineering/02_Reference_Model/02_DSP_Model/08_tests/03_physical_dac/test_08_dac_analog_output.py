"""03-08 tests: DAC electrical output (voltage, current modes, I/V conversion, DC bias)."""

import inspect
import unittest
from importlib import import_module

import numpy as np

convert_dac_output = import_module("03_physical_dac").convert_dac_output

FS = 0.2                                     # model full scale
X = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])     # -FS ... +FS -> x = -1 ... +1
XN = X / FS


def voltage(v_fs, v_mid):
    return convert_dac_output(X, FS, "voltage", v_fs, v_mid, None, None, None, None)


def current(mode, i_fs, r_t=None, bias=None):
    return convert_dac_output(X, FS, "current", None, None, mode, i_fs, r_t, bias)


class TestVoltageDac(unittest.TestCase):

    def test_bipolar_by_hand(self):
        r = voltage(1.0, 0.0)
        np.testing.assert_allclose(r["signal"], [-1.0, -0.5, 0.0, 0.5, 1.0])
        self.assertEqual((r["unit"], r["full_scale"], r["dc_level"]), ("V", 1.0, 0.0))
        self.assertNotIn("current_a", r)

    def test_unipolar_with_midscale_bias(self):
        r = voltage(1.25, 1.25)                # 0 ... 2.5 V single-supply DAC
        np.testing.assert_allclose(r["signal"], [0.0, 0.625, 1.25, 1.875, 2.5])
        self.assertEqual(r["dc_level"], 1.25)


class TestCurrentDac(unittest.TestCase):

    def test_bipolar(self):
        r = current("bipolar", 20e-3)
        np.testing.assert_allclose(r["signal"], XN * 10e-3)
        self.assertEqual((r["unit"], r["full_scale"], r["dc_level"]), ("A", 10e-3, 0.0))
        self.assertIsNone(r["current_b"])

    def test_unipolar_pin_a(self):
        r = current("unipolar", 20e-3)
        np.testing.assert_allclose(r["signal"], [0.0, 5e-3, 10e-3, 15e-3, 20e-3])
        self.assertEqual((r["full_scale"], r["dc_level"]), (10e-3, 10e-3))
        self.assertTrue(np.all(r["signal"] >= 0) and np.all(r["signal"] <= 20e-3))

    def test_differential_pins_and_difference(self):
        r = current("differential", 20e-3)
        np.testing.assert_allclose(r["current_a"] + r["current_b"], 20e-3)      # I_FS is steered
        np.testing.assert_allclose(r["signal"], r["current_a"] - r["current_b"])
        np.testing.assert_allclose(r["signal"], XN * 20e-3)
        self.assertEqual((r["full_scale"], r["dc_level"]), (20e-3, 0.0))

    def test_resistor_iv_matches_datasheet_example(self):
        # 20 mA into 25 ohm on each pin: 0.5 V peak differential, 0 V DC
        r = current("differential", 20e-3, 25.0, 0.0)
        np.testing.assert_allclose(r["signal"], XN * 0.5)
        self.assertEqual((r["unit"], r["full_scale"], r["dc_level"]), ("V", 0.5, 0.0))
        np.testing.assert_allclose(r["current_a"] * 25.0, 0.25 * (1 + XN))   # pin voltage, 0.25 V CM

    def test_inverting_tia_with_bias(self):
        r = current("unipolar", 20e-3, -50.0, 1.0)
        np.testing.assert_allclose(r["signal"], 1.0 - 50.0 * 20e-3 * (1 + XN) / 2)
        self.assertAlmostEqual(r["full_scale"], 0.5)
        self.assertAlmostEqual(r["dc_level"], 1.0 - 0.5)


class TestScaling(unittest.TestCase):

    def test_linear_so_impairments_keep_their_level(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.05, 1000)
        r = convert_dac_output(x, FS, "current", None, None, "differential", 20e-3, 25.0, 0.0)
        ratio = r["signal"] / x
        np.testing.assert_allclose(ratio, 0.5 / FS)
        # SNR in dB is unchanged by the scaling
        noisy = x + rng.normal(0, 1e-4, 1000)
        rn = convert_dac_output(noisy, FS, "current", None, None, "differential", 20e-3, 25.0, 0.0)
        snr_model = np.mean(x ** 2) / np.mean((noisy - x) ** 2)
        snr_volts = np.mean(r["signal"] ** 2) / np.mean((rn["signal"] - r["signal"]) ** 2)
        self.assertAlmostEqual(snr_model, snr_volts)

    def test_input_not_changed(self):
        x = X.copy()
        current("differential", 20e-3, 25.0, 0.0)
        np.testing.assert_array_equal(x, X)

    def test_no_default_arguments(self):
        signature = inspect.signature(convert_dac_output)
        self.assertTrue(all(p.default is inspect.Parameter.empty
                            for p in signature.parameters.values()))


class TestInvalid(unittest.TestCase):

    def test_invalid(self):
        good = np.ones(4)
        cases = [
            ((np.ones((2, 2)), FS, "voltage", 1.0, 0.0, None, None, None, None), ValueError),
            ((np.array([]), FS, "voltage", 1.0, 0.0, None, None, None, None), ValueError),
            (([1.0], FS, "voltage", 1.0, 0.0, None, None, None, None), TypeError),
            ((good + 1j, FS, "voltage", 1.0, 0.0, None, None, None, None), TypeError),
            ((np.array([np.nan]), FS, "voltage", 1.0, 0.0, None, None, None, None), ValueError),
            ((good, 0.0, "voltage", 1.0, 0.0, None, None, None, None), ValueError),
            ((good, True, "voltage", 1.0, 0.0, None, None, None, None), TypeError),
            ((good, FS, "power", 1.0, 0.0, None, None, None, None), ValueError),
            ((good, FS, "voltage", None, 0.0, None, None, None, None), ValueError),
            ((good, FS, "voltage", 1.0, None, None, None, None, None), ValueError),
            ((good, FS, "voltage", -1.0, 0.0, None, None, None, None), ValueError),
            ((good, FS, "voltage", 1.0, 0.0, "bipolar", None, None, None), ValueError),
            ((good, FS, "voltage", 1.0, 0.0, None, 20e-3, None, None), ValueError),
            ((good, FS, "current", None, None, "single", 20e-3, None, None), ValueError),
            ((good, FS, "current", None, None, "bipolar", None, None, None), ValueError),
            ((good, FS, "current", None, None, "bipolar", 0.0, None, None), ValueError),
            ((good, FS, "current", 1.0, None, "bipolar", 20e-3, None, None), ValueError),
            ((good, FS, "current", None, None, "bipolar", 20e-3, 25.0, None), ValueError),
            ((good, FS, "current", None, None, "bipolar", 20e-3, None, 0.0), ValueError),
            ((good, FS, "current", None, None, "bipolar", 20e-3, 0.0, 0.0), ValueError),
            ((good, FS, "current", None, None, "bipolar", 20e-3, "25", 0.0), TypeError),
        ]
        for args, error in cases:
            with self.assertRaises(error, msg=str(args[1:])):
                convert_dac_output(*args)


if __name__ == "__main__":
    unittest.main()
