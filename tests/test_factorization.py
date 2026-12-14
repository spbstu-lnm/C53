"""Regression tests for all factorisation methods."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import MagicMock, patch

from C53.continued_fraction import ContinuedFractionFactorization
from C53.factorization_algorithm import FactorizationAlgorithm
from C53.pollard_p_minus_one import PollardPMinusOne
from C53.pollard_rho import PollardRho, pollard_rho
from C53.progress import create_progress_bar
from C53.quadratic_sieve import QuadraticSieve


class FactorizationTests(unittest.TestCase):
    def assert_valid_factor(self, number: int, factor: int | None) -> None:
        self.assertIsNotNone(factor)
        assert factor is not None
        self.assertGreater(factor, 1)
        self.assertLess(factor, number)
        self.assertEqual(number % factor, 0)

    def test_methods_return_valid_divisors(self) -> None:
        cases = (
            (8051, pollard_rho(8051, max_iterations=10_000).factor),
            (10007 * 10009, PollardPMinusOne(1_000).factor(10007 * 10009).factor),
            (10403, QuadraticSieve(200, 10_000).factor(10403).factor),
            (1009 * 1013, ContinuedFractionFactorization(100, 10_000).factor(1009 * 1013).factor),
        )
        for number, factor in cases:
            with self.subTest(number=number):
                self.assert_valid_factor(number, factor)

    def test_all_methods_factor_documented_20_digit_number(self) -> None:
        number = 17_481_287_273_784_373_987
        results = (
            ("rho", PollardRho(max_iterations=50_000, max_attempts=100).factor(number)),
            ("p-1", PollardPMinusOne(1_000, max_attempts=100).factor(number)),
            ("qs", QuadraticSieve(1_000, 20_000, 100).factor(number)),
            ("cfrac", ContinuedFractionFactorization(1_000, 50_000, 10).factor(number)),
        )
        for method, result in results:
            with self.subTest(method=method):
                self.assert_valid_factor(number, result.factor)
                self.assertEqual(result.status, "success")

    def test_p_minus_one_retunes_bound_without_switching_algorithms(self) -> None:
        number = 8051
        result = PollardPMinusOne(1_000, progress=False).factor(number)

        self.assert_valid_factor(number, result.factor)
        self.assertLess(result.bound, 1_000)
        self.assertTrue(any(attempt.bound < 1_000 for attempt in result.attempts))
        self.assertFalse(hasattr(result, "fallback_method"))

    def test_probable_prime_inputs_do_not_enter_retry_loops(self) -> None:
        prime = 101
        algorithms = (
            PollardRho(),
            PollardPMinusOne(),
            QuadraticSieve(),
            ContinuedFractionFactorization(),
        )
        for algorithm in algorithms:
            with self.subTest(algorithm=type(algorithm).__name__):
                self.assertEqual(algorithm.factor(prime).status, "prime")

    def test_all_algorithms_implement_execution_interface(self) -> None:
        algorithms = (
            PollardRho(max_iterations=10_000, progress=False),
            PollardPMinusOne(1_000, progress=False),
            QuadraticSieve(200, 10_000, progress=False),
            ContinuedFractionFactorization(100, 10_000, progress=False),
        )
        for algorithm in algorithms:
            with self.subTest(algorithm=type(algorithm).__name__):
                self.assertIsInstance(algorithm, FactorizationAlgorithm)
                output = StringIO()
                with redirect_stdout(output):
                    algorithm.execute(8051)
                self.assertIn("Status:", output.getvalue())
                self.assertIn("Execution time:", output.getvalue())

    def test_attempt_limits_trigger_parameter_growth_not_failure(self) -> None:
        number = 8051
        p_minus_one = PollardPMinusOne(2, bases=(2,), max_attempts=3).factor(number)
        quadratic = QuadraticSieve(2, interval=1, max_attempts=3).factor(number)
        cfrac = ContinuedFractionFactorization(2, max_iterations=1, max_attempts=3).factor(number)

        self.assert_valid_factor(number, p_minus_one.factor)
        self.assertTrue(any(attempt.bound > 2 for attempt in p_minus_one.attempts))
        self.assert_valid_factor(number, quadratic.factor)
        self.assertGreater(len(quadratic.intervals), 3)
        self.assert_valid_factor(number, cfrac.factor)
        self.assertGreater(len(cfrac.attempt_bounds), 3)

    def test_progress_budget_and_work_are_cumulative(self) -> None:
        progress = create_progress_bar(
            total=2, desc="test", unit="step", enabled=False
        )
        try:
            progress.update(2)
            progress.add_budget(3)
            progress.update(1)
            self.assertEqual(progress.n, 3)
            self.assertEqual(progress.total, 5)
        finally:
            progress.close()

    def test_progress_separates_fixed_status_from_periodic_details(self) -> None:
        output = StringIO()
        progress = create_progress_bar(
            total=10,
            desc="Pollard rho",
            unit="iter",
            enabled=True,
            detail_interval=0,
        )
        try:
            status_before = progress._status_text()
            with redirect_stdout(output):
                progress.set_attempt(1)
                progress.set_description("attempt 1; B=1000")
                progress.set_eta_work_remaining(25)
                progress.set_postfix(budget=100, divisor=1)
                progress.update(1)
                status_after = progress._status_text()
            self.assertEqual(len(status_before), len(status_after))
            self.assertIn("try 00000001", status_after)
            self.assertIn("ETA~", status_after)
            self.assertIn("work_total=1", output.getvalue())
            self.assertIn("budget=100", output.getvalue())
            self.assertIn("divisor=1", output.getvalue())
            self.assertNotIn("budget=", status_after)
            self.assertNotIn("divisor=", status_after)
        finally:
            progress.close()

    def test_p_minus_one_prints_partial_report_after_keyboard_interrupt(self) -> None:
        progress = MagicMock()
        progress.update.side_effect = KeyboardInterrupt
        algorithm = PollardPMinusOne(1_000, progress=False)
        output = StringIO()

        with patch("C53.pollard_p_minus_one.create_progress_bar", return_value=progress):
            with redirect_stdout(output):
                result = algorithm.execute(8051)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(len(result.attempts), 1)
        self.assertTrue(result.attempts[0].completed)
        self.assertIn("Status: interrupted", output.getvalue())
        self.assertIn("l_i (prime:exponent)", output.getvalue())
        self.assertIn("Execution time:", output.getvalue())
        self.assertIn("Estimated time to find a factor", output.getvalue())

    def test_quadratic_sieve_prints_partial_report_after_keyboard_interrupt(self) -> None:
        progress = MagicMock()
        progress.update.side_effect = KeyboardInterrupt
        algorithm = QuadraticSieve(bound=2, interval=10, max_attempts=2, progress=False)
        output = StringIO()

        with patch("C53.quadratic_sieve.create_progress_bar", return_value=progress):
            with redirect_stdout(output):
                result = algorithm.execute(10_403)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(result.values_checked, 1)
        self.assertGreaterEqual(len(result.relations), 1)
        self.assertEqual(result.interval, (102, 102))
        self.assertIn("Factor-base history", output.getvalue())
        self.assertIn("Processed x range: 102..102", output.getvalue())
        self.assertIn("Linear dependencies:", output.getvalue())
        self.assertIn("Estimated smooth relations required", output.getvalue())

    def test_cfrac_prints_partial_report_after_keyboard_interrupt(self) -> None:
        progress = MagicMock()
        progress.n = 1
        progress.update.side_effect = KeyboardInterrupt
        algorithm = ContinuedFractionFactorization(
            bound=2, max_iterations=10, max_attempts=2, progress=False
        )
        output = StringIO()

        with (
            patch("C53.continued_fraction.create_progress_bar", return_value=progress),
            patch("C53.continued_fraction.factor_over_base",
                  side_effect=lambda value, base: [0] * len(base)),
            patch("C53.continued_fraction.factor_from_relations",
                  return_value=(None, None, None)),
            redirect_stdout(output),
        ):
            result = algorithm.execute(10_403)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(result.convergents_examined, 1)
        self.assertGreaterEqual(len(result.relations), 1)
        self.assertIn("Factor-base history", output.getvalue())
        self.assertIn("P_i | P_i^2 mod n", output.getvalue())
        self.assertIn("Linear dependencies:", output.getvalue())
        self.assertIn("Estimated smooth relations required", output.getvalue())

    def test_progress_can_be_disabled_explicitly(self) -> None:
        algorithms = (
            PollardRho(max_iterations=10_000, progress=False),
            PollardPMinusOne(100, progress=False),
            QuadraticSieve(100, 500, progress=False),
            ContinuedFractionFactorization(100, 10_000, progress=False),
        )
        for algorithm in algorithms:
            with self.subTest(algorithm=type(algorithm).__name__):
                self.assert_valid_factor(8051, algorithm.factor(8051).factor)


if __name__ == "__main__":
    unittest.main()
