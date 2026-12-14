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
    base_history: tuple[tuple[int, int, int | None], ...] = ()
    values_checked: int = 0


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
        growth_period = self.max_attempts
        attempt = 0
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
                    exponents = factor_over_base(value, base)
                    if exponents is not None:
                        relations.append(SmoothRelation(x, value, tuple(exponents)))

                    # Update the processed range before touching tqdm. If Ctrl+C
                    # arrives during display I/O, this value is still retained.
                    values_checked += 1
                    last_processed_x = x
                    intervals[-1] = (interval_start, x)
                    progress_bar.update(1)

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
                            )

                    if self.stop_on_eta and progress_bar.eta_seconds is not None:
                        return self._result(
                            number, None, base, (root, x), intervals, relations,
                            None, None, started, "eta_ready", base_history, values_checked,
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
        )

    def print_report(self, result: QuadraticSieveResult) -> None:
        print("=" * 78)
        print("QUADRATIC SIEVE")
        print(f"n = {result.number}")
        self._print_base_history(result)
        print("Factor-base rule: include -1, prime 2, and odd primes q with "
              "Jacobi(n/q)=1; exclude primes q dividing n and primes with "
              "Jacobi(n/q)=-1.")
        print(f"Processed x range: {result.interval[0]}..{result.interval[1]}")
        print(f"Scanned intervals: {format_sequence(result.intervals)}")
        print(f"Values tested: {result.values_checked}")
        print(f"Smooth relations retained: {len(result.relations)}")
        print("x | f(x)=x^2-n | exponent vector")
        for relation in result.relations[:5]:
            print(f"{relation.left} | {relation.value} | {relation.exponents}")
        if len(result.relations) > 5:
            print("... (showing the first 5 smooth relations)")
        print("Linear dependencies: in-house incremental Gaussian elimination over GF(2) "
              "(factorization_common.dependency_masks).")
        print(f"s = {result.s}")
        print(f"t = {result.t}")
        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            if result.s is None:
                print("Conclusion: a divisor was found during trial division.")
            else:
                print("Conclusion: a non-trivial gcd of s-t or s+t with n was found.")
        elif result.status == "interrupted":
            print("Conclusion: interrupted by the user; the x-range, sieve count and "
                  "smooth relations above reflect completed work up to interruption.")
            self._print_remaining_estimate(result)
        elif result.status == "eta_ready":
            print("Conclusion: stopped automatically when a measurable ETA became available; "
                  "no factor was found in the collected relations.")
            self._print_remaining_estimate(result)
        else:
            print("Conclusion: no non-trivial divisor was found in the scanned intervals.")
            self._print_remaining_estimate(result)
        print("=" * 78)

    def _print_base_history(self, result: QuadraticSieveResult) -> None:
        if not result.base_history:
            if result.status == "interrupted":
                print("Factor-base construction did not complete before interruption.")
            else:
                print("Sieve factor base was not built because an input shortcut or precheck applied.")
            return
        print("Factor-base history (bound, element count, last element):")
        for index, (bound, count, last) in enumerate(result.base_history):
            label = "initial" if index == 0 else "updated"
            if count <= 20:
                base = factor_base(result.number, bound)
                print(f"{label} base at B={bound}: {format_sequence(base, limit=20)}")
            else:
                print(f"{label} base at B={bound}: {count} elements; last={last}")

    def _print_remaining_estimate(self, result: QuadraticSieveResult) -> None:
        target_relations = len(result.factor_base) + 8
        found = len(result.relations)
        needed = max(1, target_relations - found)
        print(f"Estimated smooth relations required for the current base: {target_relations}.")
        print(f"Smooth relations found: {found}; additional relations budgeted: {needed}.")
        if not result.values_checked or not result.elapsed or not found:
            print("Estimated time to collect the required smooth values: unavailable "
                  "(no positive smooth-value sampling rate has been measured).")
            return
        values_per_second = result.values_checked / result.elapsed
        smooth_rate = found / result.values_checked
        estimated_values = needed / smooth_rate
        estimated_seconds = estimated_values / values_per_second
        print(f"Measured sieve speed: {values_per_second:.2f} values/s.")
        print(f"Observed smooth-value rate: {smooth_rate:.6f}.")
        print(f"Estimated additional values to sieve: {estimated_values:.0f}.")
        print(f"Estimated time to collect them: {estimated_seconds:.3e} s (heuristic).")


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
