"""01-01b tests: EN 300 429 framing (cl. 7.1, Fig. 2b): sync bytes, PRBS reload per 8 packets, gated sync bytes."""

import unittest
from importlib import import_module

import numpy as np

import params

ideal = import_module("01_ideal_reference")
frame_en300429 = ideal.frame_en300429
prbs15_generator = ideal.prbs15_generator
pipe01 = import_module("06_pipeline.01_ideal_reference_pipeline")


def to_bytes(bits):
    b = np.asarray(bits).reshape(-1, 8)
    return [int("".join(map(str, row)), 2) for row in b]


class TestFraming(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.bits = frame_en300429(16)
        cls.bytes = to_bytes(cls.bits)

    def test_length_and_values(self):
        self.assertEqual(len(self.bits), 16 * 188 * 8)
        self.assertTrue(set(self.bits) <= {0, 1})

    def test_first_bytes(self):
        self.assertEqual(self.bytes[:5], [0xB8, 0x03, 0xF6, 0x08, 0x34])

    def test_sync_bytes(self):
        for k in range(16):
            self.assertEqual(self.bytes[188 * k], 0xB8 if k % 8 == 0 else 0x47, k)

    def test_period_12032_bits(self):
        self.assertEqual(self.bits[:12032], self.bits[12032:24064])

    def test_data_equals_gated_prbs(self):
        prbs = to_bytes(prbs15_generator(1503 * 8))
        expected = []
        for k in range(8):
            start = k * 188                     # PRBS byte index of this packet's first data byte
            expected += prbs[start:start + 187]
        data = [b for i, b in enumerate(self.bytes[:1504]) if i % 188 != 0]
        self.assertEqual(data, expected)

    def test_invalid_input(self):
        for bad in (0, -1, 2.0, "8"):
            with self.assertRaises(ValueError):
                frame_en300429(bad)


class TestSourceSelection(unittest.TestCase):

    def test_framed_and_plain(self):
        self.assertEqual(pipe01.source_bits(100, False), prbs15_generator(100))
        self.assertEqual(pipe01.source_bits(1600, True), frame_en300429(2)[:1600])

    def test_record_lengths_are_whole_groups(self):
        group_symbols = 1504 * 8 // params.BITS_PER_SYMBOL
        self.assertEqual(params.NUM_SYMBOLS % group_symbols, 0)
        self.assertEqual(params.AWG_RECORD_SYMBOLS % group_symbols, 0)
        self.assertGreaterEqual(params.NUM_BITS, 2 ** 15 - 1)


if __name__ == "__main__":
    unittest.main()
