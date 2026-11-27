"""validation.py tests: shared input checks raise the right error type."""

import unittest

import numpy as np

from validation import (check_below_nyquist, check_integer, check_number,
                        check_optional_number, check_signal)


class TestCheckSignal(unittest.TestCase):

    def test_accepts(self):
        check_signal(np.ones(3), "x", "real", True)
        check_signal(np.ones(3) + 1j, "x", "complex", True)
        check_signal(np.ones(3) + 1j, "x", "numeric", True)
        check_signal(np.array([1.0, np.inf]), "x", "real", False)

    def test_refuses(self):
        for value, kind, error in ((np.ones(3) + 1j, "real", TypeError), (np.ones(3), "complex", TypeError),
                                   ([1.0, 2.0], "real", TypeError), (np.array(["a"]), "numeric", TypeError),
                                   (np.ones((2, 2)), "real", ValueError), (np.array([]), "real", ValueError),
                                   (np.array([1.0, np.nan]), "real", ValueError)):
            with self.assertRaises(error):
                check_signal(value, "x", kind, True)


class TestCheckNumbers(unittest.TestCase):

    def test_ranges(self):
        check_number("x", 1, "positive")
        check_number("x", 0.0, "non-negative")
        check_number("x", -2.5, "non-zero")
        check_number("x", np.float64(-1.0), "any")
        check_optional_number("x", None, "positive")
        for value, allowed in ((0.0, "positive"), (-1.0, "non-negative"), (0, "non-zero"), (np.nan, "any")):
            with self.assertRaises(ValueError):
                check_number("x", value, allowed)
        for value in (True, "1", None):
            with self.assertRaises(TypeError):
                check_number("x", value, "any")

    def test_integer_and_nyquist(self):
        check_integer("n", np.int64(3), 1)
        for value in (0, 2.0, True):
            with self.assertRaises(ValueError):
                check_integer("n", value, 1)
        check_below_nyquist("f", 5e6, 100e6)
        for f in (0.0, 50e6, np.nan):
            with self.assertRaises(ValueError):
                check_below_nyquist("f", f, 100e6)


if __name__ == "__main__":
    unittest.main()
