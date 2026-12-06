"""A small, transparent quadratic sieve implementation."""

from dataclasses import dataclass
from time import perf_counter

from .factorization_algorithm import FactorizationAlgorithm, format_sequence
from .factorization_common import (
    SmoothRelation, factor_base, factor_from_relations, factor_over_base, integer_ceil_sqrt,
    is_probable_prime, primes_up_to,
)
from .progress import create_progress_bar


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


class QuadraticSieve(FactorizationAlgorithm[QuadraticSieveResult]):
    """Factor a number using x² - n values and GF(2) elimination."""

    def __init__(
        self,
        bound: int = 100,
        interval: int = 20_000,
        max_attempts: int = 100,
        *,
        progress: bool | None = None,
    ):
        if bound < 2 or interval < 1 or max_attempts < 1:
            raise ValueError("bound, interval and max_attempts must be positive")
        self.bound = bound
        self.interval = interval
        self.max_attempts = max_attempts
        self.progress = progress

    def factor(self, number: int) -> QuadraticSieveResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return QuadraticSieveResult(number, 2, (2,), (0, 0), (), (), None, None, perf_counter() - started, "success")
        if is_probable_prime(number):
            return QuadraticSieveResult(number, None, (), (0, 0), (), (), None, None, perf_counter() - started, "prime")
        for prime in primes_up_to(self.bound):
            if 1 < prime < number and number % prime == 0:
                return QuadraticSieveResult(number, prime, (prime,), (0, 0), (), (), None, None, perf_counter() - started, "success")
        root = integer_ceil_sqrt(number)
        if root * root == number:
            return QuadraticSieveResult(number, root, (), (root, root), (), (), root, root, perf_counter() - started, "success")

        current_bound = self.bound
        base = factor_base(number, current_bound)
        relations: list[SmoothRelation] = []
        intervals: list[tuple[int, int]] = []
        first_x = root
        # Treat max_attempts as the initial work budget. The factor base grows
        # geometrically during that budget instead of returning an empty result.
        growth_period = self.max_attempts
        attempt = 0
        progress_bar = create_progress_bar(
            total=self.interval * self.max_attempts,
            desc="Quadratic sieve",
            unit="value",
            enabled=self.progress,
        )

        try:
            while True:
                last_x = first_x + self.interval - 1
                intervals.append((first_x, last_x))
                progress_bar.set_attempt(attempt + 1)
                progress_bar.set_description(
                    f"interval {attempt + 1}; B={current_bound}; "
                    f"x={first_x}..{last_x}"
                )
                progress_bar.set_eta_work_remaining(None)
                progress_bar.set_postfix(
                    B=current_bound,
                    intervals_done=attempt,
                    smooth_relations=len(relations),
                    target_relations=len(base) + 8,
                    eta_model="linear smooth-value yield",
                )

                for x in range(first_x, last_x + 1):
                    value = x * x - number
                    exponents = factor_over_base(value, base)
                    progress_bar.update(1)
                    if exponents is None:
                        continue

                    relations.append(SmoothRelation(x, value, tuple(exponents)))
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
                        return QuadraticSieveResult(number, factor, tuple(base), (root, x), tuple(intervals), tuple(relations), s, t, perf_counter() - started, "success")

                first_x = last_x + 1
                attempt += 1
                if attempt % growth_period == 0:
                    progress_bar.add_budget(self.interval * growth_period)
                    new_bound = current_bound * 2
                    new_base = factor_base(number, new_bound)
                    for prime in primes_up_to(new_bound):
                        if 1 < prime < number and number % prime == 0:
                            return QuadraticSieveResult(number, prime, (prime,), (root, first_x), tuple(intervals), tuple(relations), None, None, perf_counter() - started, "success")
                    if len(new_base) > len(base):
                        extended: list[SmoothRelation] = []
                        for relation in relations:
                            exponents = factor_over_base(relation.value, new_base)
                            if exponents is not None:
                                extended.append(SmoothRelation(relation.left, relation.value, tuple(exponents)))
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
        finally:
            progress_bar.close()

    def print_report(self, result: QuadraticSieveResult) -> None:
        print("=" * 78)
        print("QUADRATIC SIEVE")
        print(f"n = {result.number}")
        print(f"Factor base B ({len(result.factor_base)} elements): {format_sequence(result.factor_base)}")
        print(f"Sieved x range: {result.interval[0]}..{result.interval[1]}")
        print(f"Sieve attempts: {len(result.intervals)}; smooth values found: {len(result.relations)}")
        print("x | f(x) = x^2 - n | exponent vector")
        for relation in result.relations[:5]:
            print(f"{relation.left} | {relation.value} | {relation.exponents}")
        if len(result.relations) > 5:
            print("...")
        print("Linear dependencies: incremental Gaussian elimination over GF(2).")
        print(f"s = {result.s}")
        print(f"t = {result.t}")
        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            if result.s is None:
                print("Conclusion: a divisor was found during the preliminary trial division.")
            else:
                print("Conclusion: gcd(s - t, n) or gcd(s + t, n) is non-trivial.")
        else:
            print("Conclusion: no non-trivial divisor was found within the tested intervals.")
            self._print_remaining_estimate(result)
        print("=" * 78)

    def _print_remaining_estimate(self, result: QuadraticSieveResult) -> None:
        values_checked = sum(last - first + 1 for first, last in result.intervals)
        target_relations = len(result.factor_base) + 8
        if not values_checked or not result.elapsed:
            print("Estimated remaining time for one additional interval: unavailable.")
            return
        values_per_second = values_checked / result.elapsed
        relations_needed = max(1, target_relations - len(result.relations))
        if not result.relations:
            print(
                "Estimated remaining time for one additional interval: "
                f"{self.interval / values_per_second:.3e} s."
            )
            print("No smooth-value sample is available for a factorization-time forecast.")
            return
        estimated_values = (relations_needed * values_checked + len(result.relations) - 1) // len(result.relations)
        estimated_seconds = estimated_values / values_per_second
        print(f"Measured sieve speed: {values_per_second:.2f} values/s.")
        print(f"Estimated smooth relations still needed: {relations_needed}.")
        print(f"Estimated remaining time to collect them: {estimated_seconds:.3e} s.")


def quadratic_sieve_factor(
    number: int,
    bound: int = 100,
    interval: int = 20_000,
    max_attempts: int = 100,
    *,
    progress: bool | None = None,
) -> int:
    result = QuadraticSieve(
        bound, interval, max_attempts, progress=progress
    ).factor(number)
    if result.factor is None:
        raise RuntimeError(f"quadratic sieve did not find a factor (status: {result.status})")
    return result.factor
