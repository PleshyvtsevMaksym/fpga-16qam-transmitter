"""01-02 tests: EN 300 429 16-QAM map (Fig. 7) and differential coding of the 2 MSBs (cl. 8)."""

import unittest
from importlib import import_module

import numpy as np

_ideal = import_module("01_ideal_reference")
prbs15_generator = _ideal.prbs15_generator
differential_encode = _ideal.differential_encode
differential_decode = _ideal.differential_decode
qam16_en300429_mapping = _ideal.qam16_en300429_mapping
qam16_en300429_demapping = _ideal.qam16_en300429_demapping

# EN 300 429 Fig. 7 written out by hand: row = Q (+3 ... -3), column = I (-3 ... +3), bits Ik Qk b1 b0
FIG7 = {
    +3: ["1011", "1001", "0010", "0011"],
    +1: ["1010", "1000", "0000", "0001"],
    -1: ["1101", "1100", "0100", "0110"],
    -3: ["1111", "1110", "0101", "0111"],
}
I_COLUMNS = [-3, -1, +1, +3]


def word(text):
    return [int(c) for c in text]


class TestEn300429Map(unittest.TestCase):

    def test_fig7_all_16_points(self):
        for q, row in FIG7.items():
            for i, text in zip(I_COLUMNS, row):
                self.assertEqual(qam16_en300429_mapping(word(text)), ([i], [q]), text)

    def test_demapping_inverts_mapping(self):
        bits = prbs15_generator(4 * 2048)
        i, q = qam16_en300429_mapping(bits)
        self.assertEqual(qam16_en300429_demapping(i, q), bits)

    def test_msbs_select_quadrant(self):
        # Ik Qk = 00 first quadrant (I>0, Q>0), 10 second, 11 third, 01 fourth
        quadrant = {(0, 0): (1, 1), (1, 0): (-1, 1), (1, 1): (-1, -1), (0, 1): (1, -1)}
        for q, row in FIG7.items():
            for i, text in zip(I_COLUMNS, row):
                msb = (int(text[0]), int(text[1]))
                self.assertEqual((np.sign(i), np.sign(q)), quadrant[msb], text)

    def test_quadrants_are_rotations_of_first(self):
        # Same b1 b0 in every quadrant, point rotated by k * 90 degrees
        rotation = {(0, 0): 1, (1, 0): 1j, (1, 1): -1, (0, 1): -1j}
        for lsb in ((0, 0), (0, 1), (1, 0), (1, 1)):
            i0, q0 = qam16_en300429_mapping([0, 0, *lsb])
            first = complex(i0[0], q0[0])
            for msb, factor in rotation.items():
                i, q = qam16_en300429_mapping([*msb, *lsb])
                self.assertEqual(complex(i[0], q[0]), first * factor)


class TestDifferentialCoding(unittest.TestCase):

    def test_round_trip(self):
        bits = prbs15_generator(4 * 4096)
        self.assertEqual(differential_decode(differential_encode(bits)), bits)

    def test_lsbs_unchanged(self):
        bits = prbs15_generator(4 * 512)
        encoded = differential_encode(bits)
        for k in range(0, len(bits), 4):
            self.assertEqual(encoded[k + 2:k + 4], bits[k + 2:k + 4])

    def test_rotation_table_from_zero_state(self):
        # Start state I = Q = 0: AB 00 -> 0, 10 -> +90, 11 -> +180, 01 -> +270 degrees
        quadrant_msb = [(0, 0), (1, 0), (1, 1), (0, 1)]
        for ab, steps in ((( 0, 0), 0), ((1, 0), 1), ((1, 1), 2), ((0, 1), 3)):
            self.assertEqual(tuple(differential_encode([*ab, 0, 0])[:2]), quadrant_msb[steps])

    def test_invariant_to_90_degree_rotation(self):
        # A receiver locked k * 90 degrees off still decodes the same data (after the first symbol)
        bits = prbs15_generator(4 * 2048)
        i, q = qam16_en300429_mapping(differential_encode(bits))
        symbols = np.array(i) + 1j * np.array(q)
        for factor in (1j, -1, -1j):
            rotated = symbols * factor
            decoded = differential_decode(qam16_en300429_demapping(
                rotated.real.astype(int).tolist(), rotated.imag.astype(int).tolist()))
            self.assertEqual(decoded[4:], bits[4:])

    def test_rejects_bad_length(self):
        with self.assertRaises(ValueError):
            differential_encode([0, 1, 0])


if __name__ == "__main__":
    unittest.main()
