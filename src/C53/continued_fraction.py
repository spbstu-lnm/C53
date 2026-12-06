"""Continued-fraction factorisation (CFRAC) for odd composite integers."""

from dataclasses import dataclass
from time import perf_counter

from .factorization_algorithm import FactorizationAlgorithm, format_integer, format_sequence
from .factorization_common import (
    SmoothRelation, factor_base, factor_from_relations, factor_over_base, integer_sqrt,
    is_probable_prime, primes_up_to,
)
from .progress import create_progress_bar


@dataclass(frozen=True)
class ContinuedFractionResult:
    number: int
    factor: int | None
    factor_base: tuple[int, ...]
    attempt_bounds: tuple[int, ...]
    convergents: tuple[tuple[int, int], ...]
    relations: tuple[SmoothRelation, ...]
    s: int | None
    t: int | None
    elapsed: float
    status: str
    convergents_examined: int = 0


class ContinuedFractionFactorization(FactorizationAlgorithm[ContinuedFractionResult]):
    """Use convergents of sqrt(n) to obtain smooth quadratic relations."""

    def __init__(
        self,
        bound: int = 100,
        max_iterations: int = 50_000,
        max_attempts: int = 10,
        *,
        progress: bool | None = None,
    ):
        if bound < 2 or max_iterations < 1 or max_attempts < 1:
            raise ValueError("bound, max_iterations and max_attempts must be positive")
        self.bound = bound
        self.max_iterations = max_iterations
        self.max_attempts = max_attempts
        self.progress = progress

    def factor(self, number: int) -> ContinuedFractionResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return ContinuedFractionResult(number, 2, (2,), (), (), (), None, None, perf_counter() - started, "success")
        root = integer_sqrt(number)
        if root * root == number:
            return ContinuedFractionResult(number, root, (), (), (), (), root, root, perf_counter() - started, "success")

        if is_probable_prime(number):
            return ContinuedFractionResult(number, None, (), (), (), (), None, None, perf_counter() - started, "prime")

        attempt_bounds: list[int] = []
        convergent_samples: list[tuple[int, int]] = []
        convergents_examined = 0
        all_relations: list[SmoothRelation] = []
        seen_relations: set[int] = set()
        attempt = 0
        stage_work_budget = self.max_iterations * self.max_attempts * (self.max_attempts + 1) // 2
        progress_bar = create_progress_bar(
            total=stage_work_budget,
            desc="CFRAC",
            unit="conv",
            enabled=self.progress,
        )

        try:
            while True:
                stage = attempt // self.max_attempts
                pass_in_stage = attempt % self.max_attempts
                current_bound = self.bound * (stage + 1)
                iteration_limit = self.max_iterations * (pass_in_stage + 1)
                if not attempt_bounds or attempt_bounds[-1] != current_bound:
                    attempt_bounds.append(current_bound)

                for prime in primes_up_to(current_bound):
                    if 1 < prime < number and number % prime == 0:
                        return ContinuedFractionResult(number, prime, (prime,), tuple(attempt_bounds), (), (), None, None, perf_counter() - started, "success")

                progress_bar.set_attempt(attempt + 1)
                progress_bar.set_description(
                    f"B={current_bound:,}; pass {pass_in_stage + 1}/{self.max_attempts}"
                )
                progress_bar.set_eta_work_remaining(None)
                progress_bar.set_postfix(
                    B=current_bound,
                    passes_done=attempt,
                    smooth_relations=len(all_relations),
                    convergents_total=convergents_examined,
                    eta_model="linear smooth-relation yield",
                )
                base, convergents, relations, _, _, _, examined = self._run_attempt(
                    number, root, current_bound, iteration_limit, progress_bar
                )
                convergents_examined += examined
                if not convergent_samples:
                    convergent_samples.extend(convergents)

                # A larger factor base can make a previously non-smooth value
                # usable. Re-factor every distinct relation over the current base.
                for relation in relations:
                    if relation.left not in seen_relations:
                        seen_relations.add(relation.left)
                        all_relations.append(relation)
                normalized_relations: list[SmoothRelation] = []
                for relation in all_relations:
                    exponents = factor_over_base(relation.value, base)
                    if exponents is not None:
                        normalized_relations.append(SmoothRelation(relation.left, relation.value, tuple(exponents)))
                all_relations = normalized_relations
                factor, s, t = factor_from_relations(number, base, all_relations)
                target_relations = len(base) + 8
                if all_relations:
                    relations_needed = max(1, target_relations - len(all_relations))
                    estimated_more = (
                        relations_needed * max(1, progress_bar.n) + len(all_relations) - 1
                    ) // len(all_relations)
                    progress_bar.set_eta_work_remaining(max(1, estimated_more))
                else:
                    progress_bar.set_eta_work_remaining(None)
                progress_bar.set_postfix(
                    B=current_bound,
                    passes_done=attempt,
                    smooth_relations=len(all_relations),
                    target_relations=target_relations,
                    convergents_total=convergents_examined,
                )
                if factor is not None:
                    return ContinuedFractionResult(number, factor, tuple(base), tuple(attempt_bounds), tuple(convergent_samples), tuple(all_relations), s, t, perf_counter() - started, "success", convergents_examined)
                attempt += 1
                if pass_in_stage + 1 == self.max_attempts:
                    # Start the next factor-base stage without resetting the
                    # cumulative work count or elapsed-time estimate.
                    progress_bar.add_budget(stage_work_budget)
        finally:
            progress_bar.close()

    def _run_attempt(
        self,
        number: int,
        root: int,
        bound: int,
        max_iterations: int | None = None,
        progress_bar=None,
    ) -> tuple[list[int], list[tuple[int, int]], list[SmoothRelation], int | None, int | None, int | None, int]:
        base = factor_base(number, bound)
        relations: list[SmoothRelation] = []
        convergents: list[tuple[int, int]] = []
        convergents_examined = 0
        m, denominator, term = 0, 1, root
        prev2_num, prev_num = 0, 1
        prev2_den, prev_den = 1, 0
        target = len(base) + 8
        for _ in range(max_iterations if max_iterations is not None else self.max_iterations):
            numerator = term * prev_num + prev2_num
            convergent_denominator = term * prev_den + prev2_den
            prev2_num, prev_num = prev_num, numerator
            prev2_den, prev_den = prev_den, convergent_denominator
            m = denominator * term - m
            denominator = (number - m * m) // denominator
            if denominator == 0:
                break
            term = (root + m) // denominator
            value = numerator * numerator - number * convergent_denominator * convergent_denominator
            if len(convergents) < 5:
                convergents.append((numerator, numerator * numerator % number))
            convergents_examined += 1
            if progress_bar is not None:
                progress_bar.update(1)
            exponents = factor_over_base(value, base)
            if exponents is not None:
                relations.append(SmoothRelation(numerator, value, tuple(exponents)))
                if progress_bar is not None:
                    progress_bar.set_postfix(smooth=len(relations), base_size=len(base))
                if len(relations) >= target:
                    factor, s, t = factor_from_relations(number, base, relations)
                    if factor is not None:
                        return base, convergents, relations, factor, s, t, convergents_examined
        return base, convergents, relations, None, None, None, convergents_examined

    def print_report(self, result: ContinuedFractionResult) -> None:
        print("=" * 78)
        print("CONTINUED FRACTION FACTORISATION")
        print(f"n = {format_integer(result.number)}")
        print(f"Factor-base bounds tried: {result.attempt_bounds}")
        print(f"Final factor base ({len(result.factor_base)} elements): {format_sequence(result.factor_base)}")
        examined = result.convergents_examined or len(result.convergents)
        print(f"Convergents examined: {examined}; smooth relations: {len(result.relations)}")
        print("P_i | P_i^2 mod n | exponent vector")
        for relation in result.relations[:5]:
            print(f"{format_integer(relation.left)} | {format_integer(relation.left * relation.left % result.number)} | {relation.exponents}")
        if len(result.relations) > 5:
            print("...")
        print("Linear dependencies: incremental Gaussian elimination over GF(2).")
        print(f"s = {format_integer(result.s) if result.s is not None else None}")
        print(f"t = {format_integer(result.t) if result.t is not None else None}")
        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {format_integer(result.number)} = {format_integer(result.factor)} * {format_integer(result.number // result.factor)}")
            if result.s is None:
                print("Conclusion: a divisor was found during the preliminary trial division.")
            else:
                print("Conclusion: gcd(s - t, n) or gcd(s + t, n) is non-trivial.")
        else:
            print("Conclusion: no non-trivial divisor was found for the tested bases.")
            self._print_remaining_estimate(result)
        print("=" * 78)

    def _print_remaining_estimate(self, result: ContinuedFractionResult) -> None:
        convergents_checked = result.convergents_examined or len(result.convergents)
        target_relations = len(result.factor_base) + 8
        if not convergents_checked or not result.elapsed:
            print("Estimated remaining time for one additional pass: unavailable.")
            return
        convergents_per_second = convergents_checked / result.elapsed
        relations_needed = max(1, target_relations - len(result.relations))
        if not result.relations:
            print(
                "Estimated remaining time for one additional pass: "
                f"{self.max_iterations / convergents_per_second:.3e} s."
            )
            print("No smooth-value sample is available for a factorization-time forecast.")
            return
        estimated_convergents = (
            relations_needed * convergents_checked + len(result.relations) - 1
        ) // len(result.relations)
        estimated_seconds = estimated_convergents / convergents_per_second
        print(f"Measured convergent speed: {convergents_per_second:.2f} values/s.")
        print(f"Estimated smooth relations still needed: {relations_needed}.")
        print(f"Estimated remaining time to collect them: {estimated_seconds:.3e} s.")


def continued_fraction_factor(
    number: int,
    bound: int = 100,
    max_iterations: int = 50_000,
    max_attempts: int = 10,
    *,
    progress: bool | None = None,
) -> int:
    result = ContinuedFractionFactorization(bound, max_iterations, max_attempts, progress=progress).factor(number)
    if result.factor is None:
        raise RuntimeError(f"continued-fraction method did not find a factor (status: {result.status})")
    return result.factor
