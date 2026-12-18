"""A small, transparent quadratic sieve implementation."""

from dataclasses import dataclass
from math import log10
from time import perf_counter

from .factorization_algorithm import (
    FactorizationAlgorithm, estimate_smooth_relation_eta,
    format_factor_base_history, format_sequence,
)
from .factorization_common import (
    SmoothRelation, factor_base, factor_from_relations, factor_over_base, integer_ceil_sqrt,
    is_probable_prime, primes_up_to,
)
from .progress import (
    create_progress_bar, estimate_log10_seconds, format_log10_seconds,
)


@dataclass(frozen=True)
class QuadraticSieveResult:
    number: int
    factor: int | None
    factor_base: tuple[int, ...]
    interval: tuple[int, int]
    intervals: tuple[tuple[int, int], ...]
    relations: tuple[SmoothRelation, ...]
    s: int | None
    t: int | None
    elapsed: float
    status: str
    base_history: tuple[tuple[int, int, int | None], ...] = ()
    values_checked: int = 0
    main_operation_elapsed: float = 0.0
    main_operation_count: int = 0


def format_exponent_vector(exponents: tuple[int, ...], compact_threshold: int = 20) -> str:
    """Format exponents, compacting long vectors to odd-entry indices."""
    if len(exponents) <= compact_threshold:
        return str(exponents)
    odd_indices = tuple(index for index, exponent in enumerate(exponents) if exponent % 2)
    return f"ones in (alpha_i mod 2), 0-based indices: {odd_indices}"


class QuadraticSieve(FactorizationAlgorithm[QuadraticSieveResult]):
    """Factor a number using x² - n values and GF(2) elimination."""

    def __init__(
        self,
        bound: int = 100,
        interval: int = 20_000,
        max_attempts: int = 100,
        *,
        progress: bool | None = None,
        stop_on_eta: bool = False,
    ):
        if bound < 2 or interval < 1 or max_attempts < 1:
            raise ValueError("bound, interval and max_attempts must be positive")
        self.bound = bound
        self.interval = interval
        self.max_attempts = max_attempts
        self.progress = progress
        self.stop_on_eta = stop_on_eta

    def factor(self, number: int) -> QuadraticSieveResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return self._result(number, 2, (2,), (0, 0), (), (), None, None, started, "success")
        if is_probable_prime(number):
            return self._result(number, None, (), (0, 0), (), (), None, None, started, "prime")
        for prime in primes_up_to(self.bound):
            if 1 < prime < number and number % prime == 0:
                return self._result(number, prime, (prime,), (0, 0), (), (), None, None, started, "success")
        root = integer_ceil_sqrt(number)
        if root * root == number:
            return self._result(number, root, (), (root, root), (), (), root, root, started, "success")

        current_bound = self.bound
        base: list[int] = []
        base_history: list[tuple[int, int, int | None]] = []
        relations: list[SmoothRelation] = []
        intervals: list[tuple[int, int]] = []
        first_x = root
        last_processed_x = root - 1
        values_checked = 0
        main_operation_elapsed = 0.0
        main_operation_count = 0
        growth_period = self.max_attempts
        attempt = 0
        bound_for_budget = self.bound
        worst_case_stages = 0
        while bound_for_budget < root:
            worst_case_stages += 1
            bound_for_budget *= 2
        worst_case_check_budget = (
            worst_case_stages * self.max_attempts * self.interval
        )
        progress_bar = create_progress_bar(
            total=self.interval * self.max_attempts,
            desc="Quadratic sieve",
            unit="value",
            enabled=self.progress,
        )

        try:
            base = factor_base(number, current_bound)
            base_history.append(self._base_summary(current_bound, base))
            while True:
                interval_start = first_x
                interval_end = interval_start + self.interval - 1
                intervals.append((interval_start, interval_start - 1))
                progress_bar.set_attempt(attempt + 1)
                progress_bar.set_description(
                    f"interval {attempt + 1}; B={current_bound}; "
                    f"x={interval_start}..{interval_end}"
                )
                progress_bar.set_eta_work_remaining(None)
                progress_bar.set_postfix(
                    B=current_bound,
                    intervals_done=attempt,
                    smooth_relations=len(relations),
                    target_relations=len(base) + 8,
                )

                for x in range(interval_start, interval_end + 1):
                    value = x * x - number
                    operation_started = perf_counter()
                    exponents = factor_over_base(value, base)
                    main_operation_elapsed += perf_counter() - operation_started
                    main_operation_count += 1
                    if exponents is not None:
                        relations.append(SmoothRelation(x, value, tuple(exponents)))

                    # Update the processed range before touching tqdm. If Ctrl+C
                    # arrives during display I/O, this value is still retained.
                    values_checked += 1
                    last_processed_x = x
                    intervals[-1] = (interval_start, x)
                    progress_bar.update(1)
                    progress_bar.set_complexity_eta_log10_seconds(
                        self._estimate_worst_case_eta_log10_seconds(
                            number, self.bound, progress_bar.n,
                            main_operation_elapsed, main_operation_count, len(base),
                            root_bound=root,
                            total_check_budget=worst_case_check_budget,
                        )
                    )

                    if exponents is not None:
                        relations_needed = max(1, len(base) + 8 - len(relations))
                        estimated_more = (
                            relations_needed * progress_bar.n + len(relations) - 1
                        ) // len(relations)
                        progress_bar.set_eta_work_remaining(max(1, estimated_more))
                        progress_bar.set_postfix(
                            B=current_bound,
                            intervals_done=attempt,
                            smooth_relations=len(relations),
                            target_relations=len(base) + 8,
                            x=x,
                        )
                        factor, s, t = factor_from_relations(number, base, relations)
                        if factor is not None:
                            return self._result(
                                number, factor, base, (root, x), intervals, relations,
                                s, t, started, "success", base_history, values_checked,
                                main_operation_elapsed, main_operation_count,
                            )

                    if self.stop_on_eta and progress_bar.eta_seconds is not None:
                        return self._result(
                            number, None, base, (root, x), intervals, relations,
                            None, None, started, "eta_ready", base_history, values_checked,
                            main_operation_elapsed, main_operation_count,
                        )

                first_x = interval_end + 1
                attempt += 1
                if attempt % growth_period == 0:
                    progress_bar.add_budget(self.interval * growth_period)
                    new_bound = current_bound * 2
                    new_base = factor_base(number, new_bound)
                    base_history.append(self._base_summary(new_bound, new_base))
                    for prime in primes_up_to(new_bound):
                        if 1 < prime < number and number % prime == 0:
                            return self._result(
                                number, prime, new_base, (root, last_processed_x),
                                intervals, relations, None, None, started, "success",
                                base_history, values_checked,
                                main_operation_elapsed, main_operation_count,
                            )
                    if len(new_base) > len(base):
                        extended: list[SmoothRelation] = []
                        for relation in relations:
                            exponents = factor_over_base(relation.value, new_base)
                            if exponents is not None:
                                extended.append(
                                    SmoothRelation(relation.left, relation.value, tuple(exponents))
                                )
                        relations = extended
                        base = new_base
                    current_bound = new_bound
                    if relations:
                        relations_needed = max(1, len(base) + 8 - len(relations))
                        estimated_more = (
                            relations_needed * max(1, progress_bar.n) + len(relations) - 1
                        ) // len(relations)
                        progress_bar.set_eta_work_remaining(max(1, estimated_more))
                    progress_bar.set_postfix(
                        B=current_bound,
                        intervals_done=attempt,
                        smooth_relations=len(relations),
                        target_relations=len(base) + 8,
                    )
        except KeyboardInterrupt:
            return self._result(
                number, None, base, (root, last_processed_x), intervals, relations,
                None, None, started, "interrupted", base_history, values_checked,
                main_operation_elapsed, main_operation_count,
            )
        finally:
            progress_bar.close()

    @staticmethod
    def _base_summary(bound: int, base: list[int]) -> tuple[int, int, int | None]:
        return bound, len(base), base[-1] if base else None

    @staticmethod
    def _result(
        number: int,
        factor: int | None,
        base: tuple[int, ...] | list[int],
        interval: tuple[int, int],
        intervals: list[tuple[int, int]] | tuple[tuple[int, int], ...],
        relations: list[SmoothRelation] | tuple[SmoothRelation, ...],
        s: int | None,
        t: int | None,
        started: float,
        status: str,
        base_history: list[tuple[int, int, int | None]] | tuple[tuple[int, int, int | None], ...] = (),
        values_checked: int = 0,
        main_operation_elapsed: float = 0.0,
        main_operation_count: int = 0,
    ) -> QuadraticSieveResult:
        return QuadraticSieveResult(
            number=number,
            factor=factor,
            factor_base=tuple(base),
            interval=interval,
            intervals=tuple(intervals),
            relations=tuple(relations),
            s=s,
            t=t,
            elapsed=perf_counter() - started,
            status=status,
            base_history=tuple(base_history),
            values_checked=values_checked,
            main_operation_elapsed=main_operation_elapsed,
            main_operation_count=main_operation_count,
        )

    def _estimate_worst_case_eta_log10_seconds(
        self,
        number: int,
        initial_bound: int,
        completed_checks: int,
        measured_seconds: float,
        measured_checks: int,
        current_base_size: int,
        *,
        root_bound: int | None = None,
        total_check_budget: int | None = None,
    ) -> float | None:
        """Estimate the remaining bounded search through O(sqrt(n)*log n) intervals.

        The factor base doubles after each ``max_attempts`` intervals.  Once
        its bound reaches ceil(sqrt(n)), the algorithm's direct prime check
        must find a non-trivial factor of a composite input.
        """
        root = root_bound if root_bound is not None else integer_ceil_sqrt(number)
        if total_check_budget is None:
            bound = initial_bound
            stages = 0
            while bound < root:
                stages += 1
                bound *= 2
            total_check_budget = stages * self.max_attempts * self.interval
        total_checks = total_check_budget
        remaining_checks = max(0, total_checks - completed_checks)
        if remaining_checks == 0 or current_base_size <= 0:
            return None
        max_base_size = root + 1
        return estimate_log10_seconds(
            remaining_checks,
            measured_seconds,
            measured_checks,
            complexity_scale_log10=(
                log10(max_base_size) - log10(current_base_size)
            ),
        )

    def print_report(self, result: QuadraticSieveResult) -> None:
        print("=" * 78)
        print("QUADRATIC SIEVE")
        print(f"n = {result.number}")
        print(format_factor_base_history(
            result.base_history,
            lambda bound: factor_base(result.number, bound),
        ))
        print("Factor-base rule: include -1, 2 and odd primes q with Jacobi(n/q)=1; "
              "exclude q | n or Jacobi(n/q)=-1.")
        print(f"Sieved x range: {result.interval[0]}..{result.interval[1]}")
        print(f"Sieved intervals: {format_sequence(result.intervals)}")
        print(f"Values tested by the sieve: {result.values_checked}")
        print(f"D-smooth f(x) values found: {len(result.relations)}")
        print("x | f(x) = x^2 - n | exponent vector alpha")
        if len(result.factor_base) > 20:
            print("Long vectors: indices i where alpha_i mod 2 = 1 (0-based).")
        for relation in result.relations[:5]:
            print(
                f"{relation.left} | {relation.value} | "
                f"{format_exponent_vector(relation.exponents)}"
            )
        if len(result.relations) > 5:
            print("... (showing the first 5 D-smooth values)")
        print("Linear-dependence search: Gaussian elimination over GF(2).")
        print(f"s = {result.s}")
        print(f"t = {result.t}")
        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            print("Conclusion: factor found by trial division." if result.s is None
                  else "Conclusion: factor found via gcd(s +/- t, n).")
        elif result.status == "interrupted":
            print("Conclusion: interrupted.")
            self._print_remaining_estimate(result)
        elif result.status == "eta_ready":
            print("Conclusion: stopped at ETA availability.")
            self._print_remaining_estimate(result)
        else:
            print("Conclusion: no factor found.")
            self._print_remaining_estimate(result)
        print("=" * 78)

    def _print_remaining_estimate(self, result: QuadraticSieveResult) -> None:
        target = len(result.factor_base) + 8
        found = len(result.relations)
        estimate = estimate_smooth_relation_eta(result.elapsed, found, target)
        print(f"Smooth relations: {found}/{target}.")
        worst_case_eta = self._estimate_worst_case_eta_log10_seconds(
            result.number,
            self.bound,
            result.values_checked,
            result.main_operation_elapsed,
            result.main_operation_count,
            len(result.factor_base),
        )
        print(
            "Worst-case factor ETA (trial-division fallback, "
            "O(A*I*log(sqrt(n)/B0)) candidate checks): "
            f"{format_log10_seconds(worst_case_eta)}."
        )
        if result.main_operation_count:
            print(
                "Measured factor-base checks: "
                f"{result.main_operation_count}; "
                f"total check time: {result.main_operation_elapsed:.6f} s."
            )
        if estimate is None:
            print("Relation ETA: n/a.")
        else:
            print(f"Estimated relation ETA: {estimate:.3e} s (heuristic).")


def quadratic_sieve_factor(
    number: int,
    bound: int = 100,
    interval: int = 20_000,
    max_attempts: int = 100,
    *,
    progress: bool | None = None,
    stop_on_eta: bool = False,
) -> int:
    result = QuadraticSieve(
        bound, interval, max_attempts, progress=progress,
        stop_on_eta=stop_on_eta,
    ).factor(number)
    if result.factor is None:
        raise RuntimeError(f"quadratic sieve did not find a factor (status: {result.status})")
    return result.factor
