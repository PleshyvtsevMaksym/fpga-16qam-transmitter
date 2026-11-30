"""FINAL Annex A check (SYS-007/008): the template test itself, on known filters."""

import unittest
from importlib import import_module

import numpy as np

import params

final = import_module("07_graph_report.15_section_final")
design_rrc = import_module("01_ideal_reference").design_rrc


class TestAnnexA(unittest.TestCase):

    def setUp(self):
        self.offsets = np.linspace(0, 3 * final.FN, 3001)

    def check(self, span):
        h = design_rrc(params.RRC_ROLLOFF, span, params.SAMPLES_PER_SYMBOL)
        return final.annex_a_check(self.offsets, final._rrc_response(h, self.offsets))[0]

    def test_baseline_span_passes(self):
        c = self.check(params.RRC_SPAN)
        self.assertTrue(c["pass"], c)
        self.assertLess(c["gd_ripple"], 1e-9)          # symmetric FIR: constant group delay

    def test_short_span_fails_rejection(self):
        c = self.check(16)
        self.assertFalse(c["pass"])
        self.assertLess(c["rejection"], 43.0)

    def test_sinc_droop(self):
        self.assertAlmostEqual(final._sinc_droop(0.0), 1.0)
        self.assertLess(20 * np.log10(final._sinc_droop(params.IF_FREQUENCY)), 0)


if __name__ == "__main__":
    unittest.main()
