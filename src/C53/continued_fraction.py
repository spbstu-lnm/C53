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
    base_history: tuple[tuple[int, int, int | None], ...] = ()


class ContinuedFractionFactorization(FactorizationAlgorithm[ContinuedFractionResult]):
    """Use convergents of sqrt(n) to obtain smooth quadratic relations."""

    def __init__(
        self,
        bound: int = 100,
        max_iterations: int = 50_000,
        max_attempts: int = 10,
        *,
        progress: bool | None = None,
        stop_on_eta: bool = False,
    ):
        if bound < 2 or max_iterations < 1 or max_attempts < 1:
            raise ValueError("bound, max_iterations and max_attempts must be positive")
        self.bound = bound
        self.max_iterations = max_iterations
        self.max_attempts = max_attempts
        self.progress = progress
        self.stop_on_eta = stop_on_eta

    def factor(self, number: int) -> ContinuedFractionResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return self._result(number, 2, (2,), (), (), (), None, None, started, "success")
        root = integer_sqrt(number)
        if root * root == number:
            return self._result(number, root, (), (), (), (), root, root, started, "success")

        if is_probable_prime(number):
            return self._result(number, None, (), (), (), (), None, None, started, "prime")

        attempt_bounds: list[int] = []
        base_history: list[tuple[int, int, int | None]] = []
        convergent_samples: list[tuple[int, int]] = []
        convergents_examined = 0
        all_relations: list[SmoothRelation] = []
        seen_relations: set[int] = set()
        attempt = 0
        current_base: list[int] = []
        current_bound = self.bound
        stage_work_budget = (
            self.max_iterations * self.max_attempts * (self.max_attempts + 1) // 2
        )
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
                    current_base = factor_base(number, current_bound)
                    base_history.append(self._base_summary(current_bound, current_base))

                for prime in primes_up_to(current_bound):
                    if 1 < prime < number and number % prime == 0:
                        return self._result(
                            number, prime, (prime,), attempt_bounds, convergent_samples,
                            all_relations, None, None, started, "success",
                            convergents_examined, base_history,
                        )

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
                )
                base, convergents, relations, _, _, _, examined, interrupted, eta_ready = self._run_attempt(
                    number, root, current_bound, iteration_limit, progress_bar,
                    current_base, seen_relations,
                )
                current_base = base
                convergents_examined += examined
                if not convergent_samples:
                    convergent_samples.extend(convergents)

                # Retain all distinct smooth relations as the base expands.
                for relation in relations:
                    if relation.left not in seen_relations:
                        seen_relations.add(relation.left)
                        all_relations.append(relation)
                normalized_relations: list[SmoothRelation] = []
                for relation in all_relations:
                    exponents = factor_over_base(relation.value, current_base)
                    if exponents is not None:
                        normalized_relations.append(
                            SmoothRelation(relation.left, relation.value, tuple(exponents))
                        )
                all_relations = normalized_relations

                factor, s, t = factor_from_relations(number, current_base, all_relations)
                target_relations = len(current_base) + 8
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
                    return self._result(
                        number, factor, current_base, attempt_bounds, convergent_samples,
                        all_relations, s, t, started, "success", convergents_examined,
                        base_history,
                    )
                if interrupted:
                    return self._result(
                        number, None, current_base, attempt_bounds, convergent_samples,
                        all_relations, None, None, started, "interrupted",
                        convergents_examined, base_history,
                    )
                if eta_ready:
                    return self._result(
                        number, None, current_base, attempt_bounds, convergent_samples,
                        all_relations, None, None, started, "eta_ready",
                        convergents_examined, base_history,
                    )

                attempt += 1
                if pass_in_stage + 1 == self.max_attempts:
                    progress_bar.add_budget(stage_work_budget)
        except KeyboardInterrupt:
            return self._result(
                number, None, current_base, attempt_bounds, convergent_samples,
                all_relations, None, None, started, "interrupted",
                convergents_examined, base_history,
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
        bounds: list[int] | tuple[int, ...],
        convergents: list[tuple[int, int]] | tuple[tuple[int, int], ...],
        relations: list[SmoothRelation] | tuple[SmoothRelation, ...],
        s: int | None,
        t: int | None,
        started: float,
        status: str,
        convergents_examined: int = 0,
        base_history: list[tuple[int, int, int | None]] | tuple[tuple[int, int, int | None], ...] = (),
    ) -> ContinuedFractionResult:
        return ContinuedFractionResult(
            number=number,
            factor=factor,
            factor_base=tuple(base),
            attempt_bounds=tuple(bounds),
            convergents=tuple(convergents),
            relations=tuple(relations),
            s=s,
            t=t,
            elapsed=perf_counter() - started,
            status=status,
            convergents_examined=convergents_examined,
            base_history=tuple(base_history),
        )

    def _run_attempt(
        self,
        number: int,
        root: int,
        bound: int,
        max_iterations: int | None = None,
        progress_bar=None,
        base: list[int] | None = None,
        known_relation_lefts: set[int] | None = None,
    ) -> tuple[
        list[int], list[tuple[int, int]], list[SmoothRelation],
        int | None, int | None, int | None, int, bool, bool
    ]:
        base = base if base is not None else factor_base(number, bound)
        known_relation_lefts = known_relation_lefts or set()
        relations: list[SmoothRelation] = []
        convergents: list[tuple[int, int]] = []
        convergents_examined = 0
        m, denominator, term = 0, 1, root
        prev2_num, prev_num = 0, 1
        prev2_den, prev_den = 1, 0
        target = len(base) + 8
        interrupted = False

        try:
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
                exponents = factor_over_base(value, base)
                if exponents is not None:
                    relations.append(SmoothRelation(numerator, value, tuple(exponents)))
                if progress_bar is not None:
                    progress_bar.update(1)
                    if exponents is not None:
                        smooth_count = len(
                            known_relation_lefts | {relation.left for relation in relations}
                        )
                        relations_needed = max(1, target - smooth_count)
                        estimated_more = (
                            relations_needed * progress_bar.n + smooth_count - 1
                        ) // smooth_count
                        progress_bar.set_eta_work_remaining(max(1, estimated_more))
                if exponents is not None and len(relations) >= target:
                    factor, s, t = factor_from_relations(number, base, relations)
                    if factor is not None:
                        return (
                            base, convergents, relations, factor, s, t,
                            convergents_examined, False, False,
                        )
                if (
                    self.stop_on_eta
                    and progress_bar is not None
                    and progress_bar.eta_seconds is not None
                ):
                    return (
                        base, convergents, relations, None, None, None,
                        convergents_examined, False, True,
                    )
        except KeyboardInterrupt:
            interrupted = True

        return (
            base, convergents, relations, None, None, None,
            convergents_examined, interrupted, False,
        )

    def print_report(self, result: ContinuedFractionResult) -> None:
        print("=" * 78)
        print("CONTINUED FRACTION FACTORISATION")
        print(f"n = {format_integer(result.number)}")
        print(f"Factor-base bounds tried: {result.attempt_bounds}")
        self._print_base_history(result)
        print("Factor-base rule: include -1, prime 2, and odd primes q with "
              "Jacobi(n/q)=1; exclude primes q dividing n and primes with "
              "Jacobi(n/q)=-1.")
        examined = result.convergents_examined or len(result.convergents)
        print(f"Convergents examined: {examined}; smooth relations retained: {len(result.relations)}")
        print("P_i | P_i^2 mod n | smooth representative P_i^2 - n*Q_i^2 | exponent vector")
        for relation in result.relations[:5]:
            residue = relation.left * relation.left % result.number
            print(
                f"{format_integer(relation.left)} | {format_integer(residue)} | "
                f"{format_integer(relation.value)} | {relation.exponents}"
            )
        if len(result.relations) > 5:
            print("... (showing the first 5 smooth relations)")
        print("Linear dependencies: in-house incremental Gaussian elimination over GF(2) "
              "(factorization_common.dependency_masks).")
        print(f"s = {format_integer(result.s) if result.s is not None else None}")
        print(f"t = {format_integer(result.t) if result.t is not None else None}")
        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {format_integer(result.number)} = "
                  f"{format_integer(result.factor)} * "
                  f"{format_integer(result.number // result.factor)}")
            if result.s is None:
                print("Conclusion: a divisor was found during the preliminary trial division.")
            else:
                print("Conclusion: gcd(s-t, n) or gcd(s+t, n) is non-trivial.")
        elif result.status == "interrupted":
            print("Conclusion: interrupted by the user; retained convergents and smooth "
                  "relations represent completed work up to interruption.")
            self._print_remaining_estimate(result)
        elif result.status == "eta_ready":
            print("Conclusion: stopped automatically when a measurable ETA became available; "
                  "no factor was found in the collected relations.")
            self._print_remaining_estimate(result)
        else:
            print("Conclusion: no non-trivial divisor was found for the tested convergents.")
            self._print_remaining_estimate(result)
        print("=" * 78)

    def _print_base_history(self, result: ContinuedFractionResult) -> None:
        if not result.base_history:
            if result.status == "interrupted":
                print("Factor-base construction did not complete before interruption.")
            else:
                print("Factor base was not built because an input shortcut or precheck applied.")
            return
        print("Factor-base history (bound, element count, last element):")
        for index, (bound, count, last) in enumerate(result.base_history):
            label = "initial" if index == 0 else "updated"
            if count <= 20:
                base = factor_base(result.number, bound)
                print(f"{label} base at B={bound}: {format_sequence(base, limit=20)}")
            else:
                print(f"{label} base at B={bound}: {count} elements; last={last}")

    def _print_remaining_estimate(self, result: ContinuedFractionResult) -> None:
        target_relations = len(result.factor_base) + 8
        found = len(result.relations)
        needed = max(1, target_relations - found)
        print(f"Estimated smooth relations required for the current base: {target_relations}.")
        print(f"Smooth relations found: {found}; additional relations budgeted: {needed}.")
        examined = result.convergents_examined or len(result.convergents)
        if not examined or not result.elapsed or not found:
            print("Estimated time to collect the required smooth values: unavailable "
                  "(no positive smooth-relation sampling rate has been measured).")
            return
        convergents_per_second = examined / result.elapsed
        smooth_rate = found / examined
        estimated_convergents = needed / smooth_rate
        estimated_seconds = estimated_convergents / convergents_per_second
        print(f"Measured convergent speed: {convergents_per_second:.2f} values/s.")
        print(f"Observed smooth-relation rate: {smooth_rate:.6f}.")
        print(f"Estimated additional convergents: {estimated_convergents:.0f}.")
        print(f"Estimated time to collect them: {estimated_seconds:.3e} s (heuristic).")


def continued_fraction_factor(
    number: int,
    bound: int = 100,
    max_iterations: int = 50_000,
    max_attempts: int = 10,
    *,
    progress: bool | None = None,
    stop_on_eta: bool = False,
) -> int:
    result = ContinuedFractionFactorization(
        bound, max_iterations, max_attempts, progress=progress,
        stop_on_eta=stop_on_eta,
    ).factor(number)
    if result.factor is None:
        raise RuntimeError(f"continued-fraction method did not find a factor (status: {result.status})")
    return result.factor
