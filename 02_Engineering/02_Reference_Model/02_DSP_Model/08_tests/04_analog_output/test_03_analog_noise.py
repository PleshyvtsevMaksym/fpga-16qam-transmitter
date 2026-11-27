"""04-03 tests: additive white Gaussian noise at a given SNR."""

import unittest
from importlib import import_module

import numpy as np

add_awgn = import_module("04_analog_output").add_awgn
add_analog_noise = import_module("04_analog_output").add_analog_noise
import inspect


def snr_db(x, y):
    return 10 * np.log10(np.mean(np.abs(x) ** 2) / np.mean(np.abs(y - x) ** 2))


class TestAwgn(unittest.TestCase):

    def test_real_snr(self):
        x = np.sin(np.arange(2 ** 18) * 0.01)
        for snr in (0.0, 10.0, 30.0):
            self.assertAlmostEqual(snr_db(x, add_awgn(x, snr, 0)), snr, delta=0.05)

    def test_complex_snr_and_circular_noise(self):
        x = np.exp(1j * np.arange(2 ** 18) * 0.01)
        y = add_awgn(x, 20.0, 1)
        self.assertAlmostEqual(snr_db(x, y), 20.0, delta=0.05)
        e = y - x
        self.assertAlmostEqual(np.var(e.real) / np.var(e.imag), 1.0, delta=0.02)
        self.assertTrue(np.iscomplexobj(y))

    def test_real_stays_real(self):
        self.assertFalse(np.iscomplexobj(add_awgn(np.ones(10), 10.0, 0)))

    def test_seed_and_none(self):
        x = np.ones(100)
        np.testing.assert_array_equal(add_awgn(x, 10.0, 4), add_awgn(x, 10.0, 4))
        self.assertFalse(np.array_equal(add_awgn(x, 10.0, 4), add_awgn(x, 10.0, 5)))
        y = add_awgn(x, None, 4)
        np.testing.assert_array_equal(y, x)
        self.assertIsNot(y, x)

    def test_invalid(self):
        for x in (np.ones((2, 2)), np.array([])):
            with self.assertRaises(ValueError):
                add_awgn(x, 10.0, 0)


class TestAnalogNoise(unittest.TestCase):
    """Amplifier noise from datasheet densities (hand calculation in the comments)."""

    FS_A = 800e6
    X = 0.1 * np.sin(2 * np.pi * 5e6 / 800e6 * np.arange(200000))
    ARGS = (4e-9, 2.5e-12, 25.0, 0.5, 290.0)

    def test_hand_calculation(self):
        # e_in = sqrt(16 + 0.0039 + 0.4004) nV = 4.050 nV; e_out = 2.025 nV; sigma = e_out * 2e4
        r = add_analog_noise(self.X, "V", self.FS_A, *self.ARGS, 1)
        self.assertAlmostEqual(r["noise_density"], 2.025e-9, delta=0.002e-9)
        self.assertAlmostEqual(r["noise_rms"], 40.5e-6, delta=0.05e-6)
        self.assertAlmostEqual(np.std(r["output"] - self.X) / r["noise_rms"], 1.0, delta=0.01)

    def test_noise_is_white(self):
        r = add_analog_noise(self.X, "V", self.FS_A, *self.ARGS, 2)
        spectrum = np.abs(np.fft.rfft(r["output"] - self.X)) ** 2
        low, high = np.mean(spectrum[1:len(spectrum) // 2]), np.mean(spectrum[len(spectrum) // 2:])
        self.assertAlmostEqual(low / high, 1.0, delta=0.05)

    def test_resistor_only(self):
        # e_n = 0: only 4kTR of 1 kohm at 290 K = 4.00 nV/rtHz, noise gain 1
        r = add_analog_noise(self.X, "V", self.FS_A, 0.0, None, 1000.0, 1.0, 290.0, 1)
        self.assertAlmostEqual(r["noise_density"], np.sqrt(4 * 1.380649e-23 * 290 * 1000), delta=1e-15)

    def test_off_and_seed(self):
        r = add_analog_noise(self.X, "V", self.FS_A, None, None, 25.0, 0.5, 290.0, 1)
        np.testing.assert_array_equal(r["output"], self.X)
        self.assertEqual(r["noise_rms"], 0.0)
        a = add_analog_noise(self.X, "V", self.FS_A, *self.ARGS, 7)["output"]
        b = add_analog_noise(self.X, "V", self.FS_A, *self.ARGS, 7)["output"]
        np.testing.assert_array_equal(a, b)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            add_analog_noise(self.X, "A", self.FS_A, *self.ARGS, 1)
        with self.assertRaises(ValueError):
            add_analog_noise(self.X, "V", self.FS_A, None, 1e-12, 25.0, 0.5, 290.0, 1)
        for bad in ((-1e-9, None, 25.0, 0.5, 290.0), (4e-9, None, -1.0, 0.5, 290.0),
                    (4e-9, None, 25.0, np.nan, 290.0), (4e-9, None, 25.0, 0.5, -1.0)):
            with self.assertRaises(ValueError):
                add_analog_noise(self.X, "V", self.FS_A, *bad, 1)
        with self.assertRaises(ValueError):
            add_analog_noise(np.array([]), "V", self.FS_A, *self.ARGS, 1)
        with self.assertRaises(TypeError):
            add_analog_noise(self.X + 0j, "V", self.FS_A, *self.ARGS, 1)

    def test_no_default_arguments(self):
        signature = inspect.signature(add_analog_noise)
        self.assertTrue(all(p.default is inspect.Parameter.empty
                            for p in signature.parameters.values()))


if __name__ == "__main__":
    unittest.main()
