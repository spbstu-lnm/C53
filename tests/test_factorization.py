"""Regression tests for all factorisation methods."""

import unittest

from C53.continued_fraction import ContinuedFractionFactorization
from C53.pollard_p_minus_one import PollardPMinusOne
from C53.pollard_rho import pollard_rho
from C53.quadratic_sieve import QuadraticSieve


class FactorizationTests(unittest.TestCase):
    def test_methods_return_valid_divisors(self) -> None:
        cases = (
            ("rho", 8051, pollard_rho(8051, max_iterations=10_000).factor),
            ("p-1", 10007 * 10009, PollardPMinusOne(1_000).factor(10007 * 10009).factor),
            ("qs", 10403, QuadraticSieve(200, 10_000).factor(10403).factor),
            ("cfrac", 1009 * 1013, ContinuedFractionFactorization(100, 10_000).factor(1009 * 1013).factor),
        )
        for name, number, factor in cases:
            with self.subTest(method=name):
                self.assertIsNotNone(factor)
                self.assertGreater(factor, 1)
                self.assertLess(factor, number)
                self.assertEqual(number % factor, 0)


if __name__ == "__main__":
    unittest.main()
