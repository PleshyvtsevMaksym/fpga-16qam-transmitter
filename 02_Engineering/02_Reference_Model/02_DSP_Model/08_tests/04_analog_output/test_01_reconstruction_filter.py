"""04-01 tests: reconstruction filter (prototype: gain, cutoff, stopband, causality, inputs; board LC ladder)."""

import unittest
from importlib import import_module

import numpy as np

import params

_analog = import_module("04_analog_output")
apply_reconstruction_filter = _analog.apply_reconstruction_filter
lc_ladder_response = _analog.lc_ladder_response
apply_lc_ladder_filter = _analog.apply_lc_ladder_filter

FS_A = 800e6
FC = 15e6


def tone_gain_db(filter_args, frequency):
    """Steady-state gain of a coherent tone through the filter, dB."""
    n = np.arange(80000)
    x = np.sin(2 * np.pi * frequency / FS_A * n)
    y = apply_reconstruction_filter(x, "V", FS_A, *filter_args)
    tail = slice(40000, None)
    return 20 * np.log10(np.sqrt(np.mean(y[tail] ** 2)) / np.sqrt(np.mean(x[tail] ** 2)))


def butterworth_db(order, frequency):
    """Exact Butterworth response after the bilinear transform with pre-warped cutoff."""
    omega = np.tan(np.pi * frequency / FS_A) / np.tan(np.pi * FC / FS_A)
    return -10 * np.log10(1 + omega ** (2 * order))


class TestReconstructionFilter(unittest.TestCase):

    def test_butterworth_matches_formula(self):
        for f in (1e6, 5e6, FC, 30e6, 95e6, 105e6):
            self.assertAlmostEqual(tone_gain_db(("butter", 5, FC, None, None), f),
                                   butterworth_db(5, f), delta=0.05)

    def test_cutoff_is_minus_3_db(self):
        self.assertAlmostEqual(tone_gain_db(("butter", 3, FC, None, None), FC), -3.01, delta=0.05)
        self.assertAlmostEqual(tone_gain_db(("bessel", 5, FC, None, None), FC), -3.01, delta=0.05)

    def test_dc_gain_is_one(self):
        x = np.ones(20000)
        for args in (("butter", 5, FC, None, None), ("bessel", 4, FC, None, None),
                     ("cheby1", 5, FC, 0.5, None), ("ellip", 5, FC, 0.5, 60)):
            y = apply_reconstruction_filter(x, "V", FS_A, *args)
            self.assertAlmostEqual(y[-1], 1.0, places=4, msg=args[0])

    def test_chebyshev_and_elliptic_ripple(self):
        for args in (("cheby1", 5, FC, 0.5, None), ("ellip", 5, FC, 0.5, 60)):
            for f in (2e6, 6e6, 10e6, 14e6):
                gain = tone_gain_db(args, f)
                self.assertLessEqual(gain, 0.02, msg=args[0])
                self.assertGreaterEqual(gain, -0.52, msg=args[0])
        self.assertLessEqual(tone_gain_db(("ellip", 5, FC, 0.5, 60), 95e6), -60)

    def test_steeper_types_attenuate_images_more(self):
        image = {t: tone_gain_db(a, 95e6) for t, a in (
            ("bessel", ("bessel", 5, FC, None, None)), ("butter", ("butter", 5, FC, None, None)),
            ("cheby1", ("cheby1", 5, FC, 0.5, None)))}
        self.assertLess(image["butter"], image["bessel"])
        self.assertLess(image["cheby1"], image["butter"])

    def test_bessel_has_flattest_delay(self):
        def delay_spread(args):
            delays = []
            for f in (0.5e6, 5e6, 5.675e6):
                n = np.arange(80000)
                x = np.sin(2 * np.pi * f / FS_A * n)
                y = apply_reconstruction_filter(x, "V", FS_A, *args)[40000:]
                z = x[40000:]
                phase = np.angle(np.sum(y * np.exp(-2j * np.pi * f / FS_A * n[40000:])) /
                                 np.sum(z * np.exp(-2j * np.pi * f / FS_A * n[40000:])))
                delays.append(-phase / (2 * np.pi * f))
            return np.ptp(delays)
        self.assertLess(delay_spread(("bessel", 5, FC, None, None)),
                        delay_spread(("butter", 5, FC, None, None)))

    def test_causal_and_same_length(self):
        x = np.zeros(500)
        x[200] = 1.0
        y = apply_reconstruction_filter(x, "V", FS_A, "butter", 5, FC, None, None)
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(y[:200], 0.0)
        self.assertNotEqual(y[201], 0.0)

    def test_input_not_changed_and_numpy_order(self):
        x = np.random.default_rng(1).normal(size=1000)
        copy = x.copy()
        apply_reconstruction_filter(x, "V", FS_A, "butter", np.int64(5), FC, None, None)
        np.testing.assert_array_equal(x, copy)

    def test_invalid(self):
        good = np.ones(10)
        cases = [
            ((np.ones((2, 2)), FS_A, "butter", 5, FC, None, None), ValueError),
            ((np.array([]), FS_A, "butter", 5, FC, None, None), ValueError),
            (([1.0], FS_A, "butter", 5, FC, None, None), TypeError),
            ((np.ones(3) + 1j, FS_A, "butter", 5, FC, None, None), TypeError),
            ((np.array([1.0, np.nan]), FS_A, "butter", 5, FC, None, None), ValueError),
            ((good, 0.0, "butter", 5, FC, None, None), ValueError),
            ((good, True, "butter", 5, FC, None, None), TypeError),
            ((good, FS_A, "butter", 5, FS_A / 2, None, None), ValueError),
            ((good, FS_A, "cheby2", 5, FC, None, None), ValueError),
            ((good, FS_A, "butter", 0, FC, None, None), ValueError),
            ((good, FS_A, "butter", 2.0, FC, None, None), ValueError),
            ((good, FS_A, "butter", 5, FC, 0.5, None), ValueError),
            ((good, FS_A, "bessel", 5, FC, None, 40), ValueError),
            ((good, FS_A, "cheby1", 5, FC, None, None), ValueError),
            ((good, FS_A, "cheby1", 5, FC, 0.5, 40), ValueError),
            ((good, FS_A, "ellip", 5, FC, 0.5, None), ValueError),
            ((good, FS_A, "ellip", 5, FC, 3, 2), ValueError),
            ((good, FS_A, "ellip", 5, FC, -1, 40), ValueError),
            ((good, FS_A, "ellip", 5, FC, "1", 40), TypeError),
        ]
        for args, error in cases:
            with self.assertRaises(error, msg=str(args[1:])):
                apply_reconstruction_filter(args[0], "V", *args[1:])

    def test_unit_must_be_voltage(self):
        x = np.ones(100)
        with self.assertRaises(ValueError) as error:
            apply_reconstruction_filter(x, "A", FS_A, "butter", 5, FC, None, None)
        self.assertIn("I/V", str(error.exception))
        with self.assertRaises(ValueError):
            apply_reconstruction_filter(x, "mV", FS_A, "butter", 5, FC, None, None)



# ------------------------------------------------------------------ board LC ladder

FS_A_LC = 800e6
IDEAL = dict(source_ohm=49.8, load_ohm=50.0, inductor_dcr_ohm=None, inductor_srf_hz=None, capacitor_esl_h=None)
REAL = dict(IDEAL, inductor_dcr_ohm={"L2": 1.47, "L4": 1.47}, inductor_srf_hz={"L2": 375e6, "L4": 375e6},
            capacitor_esl_h=0.5e-9)     # 1008CS-681 datasheet
# Filter-only attenuation at 45 / 55 MHz re 5 MHz from 06_Notes/Reconstruction_Filter_Candidates.md
TABLE = {"Butterworth": (46.8, 55.5), "Chebyshev 0.1 dB": (52.9, 62.1), "Bessel": (28.6, 36.6),
         "Elliptic 0.1/50": (56.6, 51.1)}


def att_db(values, f, **kw):
    h = lc_ladder_response(np.array([5e6, f]), values, **{**IDEAL, **kw})
    return float(20 * np.log10(abs(h[0] / h[1])))


def tone_gain(values, f, **kw):
    n = np.arange(60000)
    x = np.sin(2 * np.pi * f / FS_A_LC * n)
    y = apply_lc_ladder_filter(x, "V", FS_A_LC, values, **{**IDEAL, **kw})
    return np.sqrt(np.mean(y[30000:] ** 2) / np.mean(x[30000:] ** 2))


class TestLcLadder(unittest.TestCase):

    def test_dc_gain_is_one(self):
        for v in params.RECON_LC_VARIANTS.values():
            self.assertAlmostEqual(abs(lc_ladder_response(np.array([1.0]), v, **IDEAL)[0]), 1.0, places=3)

    def test_matches_bom_table(self):
        for name, (a45, a55) in TABLE.items():
            v = params.RECON_LC_VARIANTS[name]
            self.assertAlmostEqual(att_db(v, 45e6), a45, delta=0.5)
            self.assertAlmostEqual(att_db(v, 55e6), a55, delta=0.5)

    def test_butterworth_minus_3_db_near_15_mhz(self):
        v = params.RECON_LC_VARIANTS["Butterworth"]
        f = np.linspace(10e6, 20e6, 10001)
        mag = np.abs(lc_ladder_response(f, v, **IDEAL))
        self.assertAlmostEqual(f[np.argmax(mag < 1 / np.sqrt(2))] / 1e6, 15.3, delta=0.2)

    def test_digital_matches_analog(self):
        v = params.RECON_LC_VARIANTS["Chebyshev 0.1 dB"]
        for f in (5e6, 50e6):
            ana = abs(lc_ladder_response(np.array([f]), v, **REAL)[0])
            self.assertAlmostEqual(20 * np.log10(tone_gain(v, f, **REAL) / ana), 0.0, delta=0.1)

    def test_inductor_loss_lowers_gain(self):
        v = params.RECON_LC_VARIANTS["Butterworth"]
        lossless = abs(lc_ladder_response(np.array([5e6]), v, **IDEAL)[0])
        lossy = abs(lc_ladder_response(np.array([5e6]), v, **{**IDEAL, "inductor_dcr_ohm": {"L2": 1.61, "L4": 1.61}})[0])
        self.assertLess(lossy, lossless)

    def test_invalid_inputs(self):
        v = params.RECON_LC_VARIANTS["Butterworth"]
        x = np.zeros(100)
        with self.assertRaises(ValueError):
            apply_lc_ladder_filter(x, "A", FS_A_LC, v, **IDEAL)
        with self.assertRaises(ValueError):
            apply_lc_ladder_filter(x, "V", FS_A_LC, {"C1": 1e-12}, **IDEAL)
        with self.assertRaises(ValueError):
            apply_lc_ladder_filter(x, "V", FS_A_LC, dict(v, C3=-1.0), **IDEAL)
        with self.assertRaises(ValueError):
            apply_lc_ladder_filter(x, "V", FS_A_LC, v, **IDEAL, prewarp_hz=500e6)
        with self.assertRaises(ValueError):
            apply_lc_ladder_filter(x, "V", FS_A_LC, v, **{**IDEAL, "inductor_srf_hz": {"L2": 3e8}})

    def test_srf_sets_self_resonance(self):
        # Ideal 820 nH with SRF 350 MHz: C_self = 1 / ((2 pi SRF)^2 L), the series branch blocks at SRF
        v = dict(params.RECON_LC_VARIANTS["Butterworth"])
        srf = {"L2": 350e6, "L4": 350e6}
        h = abs(lc_ladder_response(np.array([200e6, 350e6]), v, **{**IDEAL, "inductor_srf_hz": srf}))
        h0 = abs(lc_ladder_response(np.array([200e6, 350e6]), v, **IDEAL))
        self.assertNotAlmostEqual(h[0], h0[0], places=6)



if __name__ == "__main__":
    unittest.main()
