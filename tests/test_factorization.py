"""Regression tests for all factorisation methods."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import MagicMock, patch

from C53.__main__ import parse_args
from C53.continued_fraction import ContinuedFractionFactorization
from C53.factorization_algorithm import (
    FactorizationAlgorithm, estimate_smooth_relation_eta, format_factor_base_history,
)
from C53.pollard_p_minus_one import (
    PollardPMinusOne,
    PollardPMinusOneAttempt,
    PollardPMinusOneResult,
)
from C53.pollard_rho import (
    PollardRho,
    PollardRhoResult,
    RhoAttempt,
    pollard_rho,
)
from C53.progress import (
    create_progress_bar, estimate_log10_seconds, format_log10_seconds,
)
from C53.quadratic_sieve import (
    QuadraticSieve, QuadraticSieveResult, format_exponent_vector,
)
from C53.factorization_common import SmoothRelation


class FactorizationTests(unittest.TestCase):
    def test_log10_runtime_estimator_and_formatter(self) -> None:
        estimate = estimate_log10_seconds(
            remaining_operations=100,
            measured_operation_seconds=2.0,
            measured_operations=10,
            complexity_scale_log10=3.0,
        )
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(estimate or 0, 4.3010299957, places=8)
        self.assertEqual(format_log10_seconds(estimate), "2e+04s")
        self.assertIsNone(estimate_log10_seconds(0, 1.0, 1))
        self.assertIsNone(estimate_log10_seconds(10, 0.0, 1))

    def test_qs_and_cfrac_worst_case_eta_estimates(self) -> None:
        number = 10_403
        qs = QuadraticSieve(bound=2, interval=10, max_attempts=2, progress=False)
        qs_eta = qs._estimate_worst_case_eta_log10_seconds(
            number, initial_bound=2, completed_checks=1,
            measured_seconds=0.001, measured_checks=1, current_base_size=3,
        )
        self.assertIsNotNone(qs_eta)

        cfrac = ContinuedFractionFactorization(
            bound=2, max_iterations=10, max_attempts=2, progress=False
        )
        cfrac_eta = cfrac._estimate_worst_case_eta_log10_seconds(
            number, completed_convergents=1,
            measured_seconds=0.001, measured_convergents=1, base_size=3,
        )
        self.assertIsNotNone(cfrac_eta)

    def test_p_minus_one_worst_case_eta_uses_measured_modular_exponentiation(self) -> None:
        number = 10_007 * 10_009
        attempts = [
            PollardPMinusOneAttempt(
                base=2 + index,
                exponents=(1, 1, 1),
                initial_divisor=1,
                divisor=1,
                elapsed=0.006,
                bound=100,
                operation_elapsed=0.005,
            )
            for index in range(5)
        ]
        estimate = PollardPMinusOne._estimate_factor_eta_log10_seconds(
            number, attempts
        )
        self.assertIsNotNone(estimate)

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

    def test_pollard_rho_report_recomputes_exact_gcd_for_each_displayed_pair(self) -> None:
        attempt = RhoAttempt(
            start=2,
            constant=1,
            first_steps=[(1, 83, 0)],
            last_steps=[(1, 83, 0)],
            divisor=83,
            elapsed=0.01,
            iterations=1,
        )
        result = PollardRhoResult(
            number=8051,
            factor=83,
            attempts=[attempt],
            elapsed=0.01,
            status="success",
            mapping="f(x) = (x^2 + k) mod n",
        )
        output = StringIO()
        with redirect_stdout(output):
            PollardRho().print_report(result)

        report = output.getvalue()
        self.assertIn("1 | 83 | 0 | 83", report)
        self.assertIn("gcd(a - b, n)", report)
        self.assertIn("Brent batch GCD: 83", report)
        self.assertIn("Brent + batched GCD", report)
        self.assertIn("Start value c: 2", report)
        self.assertNotIn("The factor decision uses", report)

    def test_pollard_rho_report_shows_only_first_and_last_attempts(self) -> None:
        attempts = [
            RhoAttempt(2, 1, [(1, 10, 5)], [(1, 10, 5)], 1, 0.01, 1),
            RhoAttempt(50, 1, [(1, 70, 60)], [(1, 70, 60)], 1, 0.02, 1),
            RhoAttempt(90, 2, [(1, 83, 0)], [(1, 83, 0)], 83, 0.03, 1),
        ]
        result = PollardRhoResult(
            number=8051,
            factor=83,
            attempts=attempts,
            elapsed=0.06,
            status="success",
            mapping="f(x) = (x^2 + k) mod n",
        )
        output = StringIO()
        with redirect_stdout(output):
            PollardRho().print_report(result)

        report = output.getvalue()
        self.assertIn("ATTEMPT 1 (first)", report)
        self.assertIn("ATTEMPT 3 (last)", report)
        self.assertNotIn("ATTEMPT 2", report)
        self.assertIn("Intermediate attempts omitted: 1", report)
        self.assertIn("Start value c: 2", report)
        self.assertIn("Start value c: 90", report)

    def test_qs_compacts_long_exponent_vectors(self) -> None:
        exponents = [0] * 24
        exponents[0] = 3
        exponents[4] = 2
        exponents[9] = 5
        exponents[21] = 1
        self.assertEqual(
            format_exponent_vector(tuple(exponents)),
            "ones in (alpha_i mod 2), 0-based indices: (0, 9, 21)",
        )
        self.assertEqual(format_exponent_vector((0, 1, 2)), "(0, 1, 2)")

        relation = SmoothRelation(101, 101**2 - 10_403, tuple(exponents))
        result = QuadraticSieveResult(
            number=10_403,
            factor=None,
            factor_base=tuple(range(24)),
            interval=(102, 102),
            intervals=((102, 102),),
            relations=(relation,),
            s=None,
            t=None,
            elapsed=0.1,
            status="interrupted",
            values_checked=1,
        )
        output = StringIO()
        with redirect_stdout(output):
            QuadraticSieve().print_report(result)
        report = output.getvalue()
        self.assertIn("D-smooth f(x) values found: 1", report)
        self.assertIn("Long vectors: indices i where alpha_i mod 2 = 1 (0-based).", report)
        self.assertIn("ones in (alpha_i mod 2), 0-based indices: (0, 9, 21)", report)
        self.assertNotIn(str(tuple(exponents)), report)

    def test_p_minus_one_prints_complete_parameter_and_attempt_history(self) -> None:
        algorithm = PollardPMinusOne(100, progress=False)
        primes_100 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                      53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
        primes_50 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
        exponents_100 = tuple(
            (prime, algorithm._prime_power_exponent(100, prime)) for prime in primes_100
        )
        exponents_50 = tuple(
            (prime, algorithm._prime_power_exponent(50, prime)) for prime in primes_50
        )
        attempts = tuple(
            PollardPMinusOneAttempt(
                base=1_001 + index,
                exponents=exponents_100 if index <= 6 else exponents_50,
                initial_divisor=1,
                divisor=None if index == 12 else 1,
                elapsed=0.01 * index,
                bound=100 if index <= 6 else 50,
                completed=index != 12,
            )
            for index in range(1, 13)
        )
        result = PollardPMinusOneResult(
            number=8_051,
            factor=None,
            bound=50,
            factor_base=primes_50,
            attempts=attempts,
            elapsed=2.0,
            status="interrupted",
            initial_bound=100,
            bounds_visited=(100, 50),
            attempts_per_bound=6,
            bound_changes=((100, 50, "three consecutive full gcds"),),
            base_history=((100, len(primes_100), primes_100[-1]),
                          (50, len(primes_50), primes_50[-1])),
        )
        output = StringIO()
        with redirect_stdout(output):
            algorithm.print_report(result)

        report = output.getvalue()
        self.assertIn("Factor base: 25 primes; last prime=97.", report)
        self.assertIn("Factor base (15 primes): " + str(primes_50), report)
        self.assertIn("l_i values: 25 entries; last=(97, 1).", report)
        self.assertIn("l_i (prime:exponent):", report)
        self.assertIn("Bound change: 100 -> 50", report)
        self.assertIn("6 | 100 | 1007 |", report)
        self.assertIn("12 | 50 | 1013 |", report)
        self.assertNotIn("... (total:", report)
        self.assertEqual(report.count(" | completed"), 11)
        self.assertIn("| interrupted", report)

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

    def test_qs_stops_when_eta_becomes_available(self) -> None:
        progress = MagicMock()
        progress.n = 0
        progress.eta_seconds = None

        def update(amount: int = 1) -> None:
            progress.n += amount

        def set_eta(work_units: float | None) -> None:
            progress.eta_seconds = 1.0 if work_units is not None else None

        progress.update.side_effect = update
        progress.set_eta_work_remaining.side_effect = set_eta
        algorithm = QuadraticSieve(
            bound=2, interval=10, max_attempts=2,
            progress=False, stop_on_eta=True,
        )
        output = StringIO()
        with (
            patch("C53.quadratic_sieve.create_progress_bar", return_value=progress),
            patch("C53.quadratic_sieve.factor_over_base",
                  side_effect=lambda value, base: [0] * len(base)),
            patch("C53.quadratic_sieve.factor_from_relations",
                  return_value=(None, None, None)),
            redirect_stdout(output),
        ):
            result = algorithm.execute(10_403)

        self.assertEqual(result.status, "eta_ready")
        self.assertEqual(result.values_checked, 1)
        self.assertGreaterEqual(len(result.relations), 1)
        self.assertIn("stopped at ETA availability", output.getvalue())
        self.assertIn("Estimated relation ETA:", output.getvalue())

    def test_cfrac_stops_when_eta_becomes_available(self) -> None:
        progress = MagicMock()
        progress.n = 0
        progress.eta_seconds = None

        def update(amount: int = 1) -> None:
            progress.n += amount

        def set_eta(work_units: float | None) -> None:
            progress.eta_seconds = 1.0 if work_units is not None else None

        progress.update.side_effect = update
        progress.set_eta_work_remaining.side_effect = set_eta
        algorithm = ContinuedFractionFactorization(
            bound=2, max_iterations=10, max_attempts=2,
            progress=False, stop_on_eta=True,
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

        self.assertEqual(result.status, "eta_ready")
        self.assertEqual(result.convergents_examined, 1)
        self.assertGreaterEqual(len(result.relations), 1)
        self.assertIn("stopped at ETA availability", output.getvalue())
        self.assertIn("Estimated relation ETA:", output.getvalue())

    def test_cli_accepts_stop_on_eta_for_qs_and_cfrac_only(self) -> None:
        for method in ("qs", "cfrac"):
            with self.subTest(method=method), patch(
                "sys.argv", ["C53", "10403", method, "--stop-on-eta"]
            ):
                self.assertTrue(parse_args().stop_on_eta)

        with patch("sys.argv", ["C53", "10403", "rho", "--stop-on-eta"]):
            with self.assertRaises(SystemExit) as error:
                parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_p_minus_one_estimates_attempt_cost_from_complexity_and_samples(self) -> None:
        number = 10_007 * 10_009
        attempts = [
            PollardPMinusOneAttempt(
                base=2 + index,
                exponents=(1, 1, 1),
                initial_divisor=1,
                divisor=1,
                elapsed=0.005,
                bound=100,
                operation_elapsed=0.005,
            )
            for index in range(5)
        ]
        estimate = PollardPMinusOne._estimate_attempt_cost(
            number, 1_000, attempts, attempts_per_bound=8
        )

        self.assertAlmostEqual(estimate.seconds_per_attempt or 0, 0.05, delta=0.005)
        self.assertAlmostEqual(estimate.batch_seconds or 0, 0.4, delta=0.04)
        self.assertEqual(estimate.calibration_attempts, 5)
        self.assertEqual(estimate.complexity_units, 1_000 * number.bit_length() ** 2)

    def test_p_minus_one_factor_eta_waits_for_operation_samples(self) -> None:
        algorithm = PollardPMinusOne(1_000, progress=False)
        attempts = tuple(
            PollardPMinusOneAttempt(
                base=2 + index,
                exponents=(1, 1, 1),
                initial_divisor=1,
                divisor=1,
                elapsed=0.05,
                bound=1_000,
                operation_elapsed=0.04,
            )
            for index in range(5)
        )
        result = PollardPMinusOneResult(
            number=18_978_873_743_908_199_018_784_222_145_100_476_356_59,
            factor=None,
            bound=1_000,
            factor_base=(2, 3, 5),
            attempts=attempts,
            elapsed=0.25,
            status="interrupted",
            initial_bound=1_000,
            bounds_visited=(1_000,),
            attempts_per_bound=6,
            base_history=((1_000, 168, 997),),
        )
        output = StringIO()
        with redirect_stdout(output):
            algorithm.print_report(result)

        report = output.getvalue()
        self.assertIn("ATTEMPT COST ESTIMATE", report)
        self.assertIn("O(B*k^2)", report)
        self.assertIn("Per-base time:", report)
        self.assertIn("Next batch (6 bases):", report)
        self.assertIn(
            "Worst-case factor ETA (exhaustive base sweep, O(n^2*k^2)): n/a.",
            report,
        )
        self.assertNotIn("Dickman function", report)
        self.assertNotIn("The complexity O(B*k^2) determines", report)

    def test_shared_report_helpers(self) -> None:
        history = ((10, 4, 7), (100, 25, 97))
        formatted = format_factor_base_history(history, lambda bound: [2, 3, 5, 7])
        self.assertIn("initial base at B=10: (2, 3, 5, 7)", formatted)
        self.assertIn("updated base at B=100: 25 elements; last=97", formatted)
        self.assertEqual(estimate_smooth_relation_eta(10.0, 5, 15), 20.0)
        self.assertIsNone(estimate_smooth_relation_eta(10.0, 0, 15))

    def test_p_minus_one_compacts_large_factor_base_history(self) -> None:
        algorithm = PollardPMinusOne(106_932, progress=False)
        result = PollardPMinusOneResult(
            number=18_978_873_743_908_199_018_784_222_145_100_476_356_59,
            factor=None,
            bound=106_932,
            factor_base=(),
            attempts=(),
            elapsed=0.0,
            status="interrupted",
            initial_bound=106_932,
            bounds_visited=(106_932,),
            base_history=((106_932, 10_191, 106_921),),
        )
        output = StringIO()
        with redirect_stdout(output):
            algorithm.print_report(result)
        report = output.getvalue()

        self.assertIn("Factor base: 10191 primes; last prime=106921.", report)
        self.assertIn("l_i values: 10191 entries; last=(106921, 1).", report)
        self.assertNotIn("(2, 3, 5, 7, 11", report)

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

    def test_complexity_eta_does_not_set_heuristic_eta(self) -> None:
        progress = create_progress_bar(
            total=1, desc="test", unit="step", enabled=False
        )
        try:
            progress._work_done = 1
            progress._started_at -= 1.0
            progress.set_complexity_eta_log10_seconds(12.0)
            self.assertIsNotNone(progress.complexity_eta_log10_seconds)
            self.assertIsNone(progress.eta_seconds)
        finally:
            progress.close()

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
                progress.set_complexity_eta_log10_seconds(123.0)
                progress.set_postfix(budget=100, divisor=1)
                progress.update(1)
                status_after = progress._status_text()
            self.assertEqual(len(status_before), len(status_after))
            self.assertIn("try 00000001", status_after)
            self.assertIn("ETA~", status_after)
            self.assertIn("WC~   10^123s", status_after)
            self.assertIn("worst_case_eta=10^123s", output.getvalue())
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
        self.assertIn("l_i values:", output.getvalue())
        self.assertIn("Execution time:", output.getvalue())
        self.assertIn(
            "Worst-case factor ETA (exhaustive base sweep, O(n^2*k^2)):",
            output.getvalue(),
        )
        self.assertIn("Per-base time: n/a (1/5 samples).", output.getvalue())

    def test_quadratic_sieve_prints_partial_report_after_keyboard_interrupt(self) -> None:
        progress = MagicMock()
        progress.eta_seconds = None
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
        self.assertIn("Sieved x range: 102..102", output.getvalue())
        self.assertIn("Linear-dependence search: Gaussian elimination over GF(2).", output.getvalue())
        self.assertIn("D-smooth f(x) values found:", output.getvalue())

    def test_cfrac_prints_partial_report_after_keyboard_interrupt(self) -> None:
        progress = MagicMock()
        progress.n = 1
        progress.eta_seconds = None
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
        self.assertIn("Dependencies: GF(2).", output.getvalue())
        self.assertIn("Smooth relations:", output.getvalue())
        self.assertIn("Worst-case factor ETA", output.getvalue())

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
