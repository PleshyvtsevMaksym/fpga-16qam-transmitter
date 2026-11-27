"""05-04 oscilloscope tests: bandwidth, sampling, ADC quantization, clipping and waveform metrics."""

from importlib import import_module
import inspect
import unittest

import numpy as np

_instruments = import_module("05_measurement_instruments")
capture_oscilloscope = _instruments.capture_oscilloscope
compute_waveform_metrics = _instruments.compute_waveform_metrics

FS_A = 800e6
N = 80000
T = np.arange(N) / FS_A


def sine(f, amplitude):
    return amplitude * np.sin(2 * np.pi * f * T)


def capture(x, bandwidth=200e6, rate=800e6, vrange=0.8, bits=8, noise=0.0, length=None, seed=1):
    return capture_oscilloscope(x, FS_A, bandwidth, rate, vrange, bits, noise, length, seed)


class TestCapture(unittest.TestCase):

    def test_passband_sine_and_lsb(self):
        # 5 MHz, 0.25 V peak, 8 bit over 0.8 V: LSB = 3.125 mV, quantization RMS = LSB / sqrt(12)
        r = capture(sine(5e6, 0.25))
        self.assertAlmostEqual(r["lsb"], 0.8 / 256)
        m = compute_waveform_metrics(r["voltage"][2000:])
        self.assertAlmostEqual(m["vrms"], 0.25 / np.sqrt(2), delta=0.002)
        self.assertAlmostEqual(m["vpp"], 0.5, delta=2 * r["lsb"])
        self.assertTrue(np.allclose(r["voltage"] / r["lsb"], np.round(r["voltage"] / r["lsb"])))

    def test_bandwidth_is_minus_3db(self):
        # A sine at the scope bandwidth comes out 3 dB lower
        r = capture(sine(200e6, 0.25), bits=16)
        ratio = compute_waveform_metrics(r["voltage"][2000:])["vrms"] / (0.25 / np.sqrt(2))
        self.assertAlmostEqual(20 * np.log10(ratio), -3.0, delta=0.2)

    def test_sampling_rate_and_record_length(self):
        r = capture(sine(5e6, 0.25), rate=200e6, length=1000)
        self.assertEqual(r["voltage"].size, 1000)
        self.assertEqual(r["sampling_rate"], 200e6)
        self.assertAlmostEqual(r["time"][1], 5e-9)

    def test_overrange_is_clipped(self):
        r = capture(sine(5e6, 0.6))
        self.assertGreater(r["clipped_samples"], 0)
        self.assertLessEqual(np.max(r["voltage"]), 0.4)
        self.assertGreaterEqual(np.min(r["voltage"]), -0.4)

    def test_noise_level_and_seed(self):
        zero = np.zeros(N)
        r = capture(zero, bits=16, noise=1e-3)
        self.assertAlmostEqual(np.std(r["voltage"]), 1e-3, delta=0.05e-3)
        np.testing.assert_array_equal(capture(zero, noise=1e-3, seed=3)["voltage"],
                                      capture(zero, noise=1e-3, seed=3)["voltage"])

    def test_invalid(self):
        x = sine(5e6, 0.25)
        for kwargs in (dict(bandwidth=400e6), dict(rate=300e6), dict(rate=1.6e9), dict(bits=0),
                       dict(noise=-1.0), dict(length=0), dict(vrange=0.0)):
            with self.assertRaises(ValueError):
                capture(x, **kwargs)
        with self.assertRaises(TypeError):
            capture(x + 0j)
        with self.assertRaises(ValueError):
            capture(np.array([]))


class TestWaveformMetrics(unittest.TestCase):

    def test_sine_crest_factor(self):
        # Sine: crest factor sqrt(2) = 3.01 dB
        m = compute_waveform_metrics(np.sin(2 * np.pi * np.arange(1000) / 100) + 0.5)
        self.assertAlmostEqual(m["crest_factor_db"], 20 * np.log10(np.sqrt(2)), delta=0.01)
        self.assertAlmostEqual(m["mean"], 0.5, places=9)
        self.assertAlmostEqual(m["vpp"], 2.0, delta=1e-3)

    def test_invalid(self):
        for v in (np.ones(10), np.array([1.0]), np.array([np.nan, 1.0])):
            with self.assertRaises(ValueError):
                compute_waveform_metrics(v)

    def test_no_default_arguments(self):
        for function in (capture_oscilloscope, compute_waveform_metrics):
            signature = inspect.signature(function)
            self.assertTrue(all(p.default is inspect.Parameter.empty
                                for p in signature.parameters.values()), function.__name__)


if __name__ == "__main__":
    unittest.main()
