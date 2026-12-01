"""Regression tests for all factorisation methods."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

from C53.continued_fraction import ContinuedFractionFactorization
from C53.factorization_algorithm import FactorizationAlgorithm
from C53.pollard_p_minus_one import PollardPMinusOne
from C53.pollard_rho import PollardRho, pollard_rho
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

    def test_all_algorithms_implement_execution_interface(self) -> None:
        algorithms = (
            PollardRho(max_iterations=10_000),
            PollardPMinusOne(1_000),
            QuadraticSieve(200, 10_000),
            ContinuedFractionFactorization(100, 10_000),
        )
        for algorithm in algorithms:
            with self.subTest(algorithm=type(algorithm).__name__):
                self.assertIsInstance(algorithm, FactorizationAlgorithm)
                output = StringIO()
                with redirect_stdout(output):
                    algorithm.execute(8051)
                self.assertIn("Status:", output.getvalue())
                self.assertIn("Execution time:", output.getvalue())

    def test_limited_algorithms_continue_attempts(self) -> None:
        number = 8051
        p_minus_one = PollardPMinusOne(2, bases=(2,), max_attempts=3).factor(number)
        quadratic = QuadraticSieve(2, interval=1, max_attempts=3).factor(number)
        cfrac = ContinuedFractionFactorization(2, max_iterations=1, max_attempts=3).factor(number)

        self.assertEqual(len(p_minus_one.attempts), 3)
        self.assertEqual(len(quadratic.intervals), 3)
        self.assertEqual(cfrac.attempt_bounds, (2, 4, 6))

    def test_unsuccessful_reports_include_time_estimates(self) -> None:
        algorithms = (
            PollardPMinusOne(2, bases=(2,), max_attempts=3),
            QuadraticSieve(2, interval=1, max_attempts=3),
            ContinuedFractionFactorization(2, max_iterations=1, max_attempts=3),
        )
        for algorithm in algorithms:
            with self.subTest(algorithm=type(algorithm).__name__):
                output = StringIO()
                with redirect_stdout(output):
                    algorithm.execute(8051)
                self.assertIn("Estimated remaining time", output.getvalue())


if __name__ == "__main__":
    unittest.main()
