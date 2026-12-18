"""Continued-fraction factorisation (CFRAC) for odd composite integers."""

from dataclasses import dataclass
from math import log10
from time import perf_counter

from .factorization_algorithm import (
    FactorizationAlgorithm, estimate_smooth_relation_eta,
    format_factor_base_history, format_integer,
)
from .factorization_common import (
    SmoothRelation, factor_base, factor_from_relations, factor_over_base,
    integer_ceil_sqrt, integer_sqrt,
    is_probable_prime, primes_up_to,
)
from .progress import (
    create_progress_bar, estimate_log10_seconds, format_log10_seconds,
)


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
    main_operation_elapsed: float = 0.0
    main_operation_count: int = 0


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
        root_bound = integer_ceil_sqrt(number)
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
        main_operation_stats: list[float | int] = [0.0, 0]
        stage_work_budget = (
            self.max_iterations * self.max_attempts * (self.max_attempts + 1) // 2
        )
        max_stages = (root_bound + self.bound - 1) // self.bound
        max_total_convergents = max_stages * stage_work_budget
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
                    current_base, seen_relations, max_total_convergents,
                    root_bound, main_operation_stats,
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
                        base_history, main_operation_stats[0], main_operation_stats[1],
                    )
                if interrupted:
                    return self._result(
                        number, None, current_base, attempt_bounds, convergent_samples,
                        all_relations, None, None, started, "interrupted",
                        convergents_examined, base_history,
                        main_operation_stats[0], main_operation_stats[1],
                    )
                if eta_ready:
                    return self._result(
                        number, None, current_base, attempt_bounds, convergent_samples,
                        all_relations, None, None, started, "eta_ready",
                        convergents_examined, base_history,
                        main_operation_stats[0], main_operation_stats[1],
                    )

                attempt += 1
                if pass_in_stage + 1 == self.max_attempts:
                    progress_bar.add_budget(stage_work_budget)
        except KeyboardInterrupt:
            return self._result(
                number, None, current_base, attempt_bounds, convergent_samples,
                all_relations, None, None, started, "interrupted",
                convergents_examined, base_history,
                main_operation_stats[0], main_operation_stats[1],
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
        main_operation_elapsed: float = 0.0,
        main_operation_count: int = 0,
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
            main_operation_elapsed=main_operation_elapsed,
            main_operation_count=main_operation_count,
        )

    def _estimate_worst_case_eta_log10_seconds(
        self,
        number: int,
        completed_convergents: int,
        measured_seconds: float,
        measured_convergents: int,
        base_size: int,
        *,
        root_bound: int | None = None,
        max_total_convergents: int | None = None,
    ) -> float | None:
        """Estimate remaining work through the direct trial-division fallback.

        The factor-base bound grows linearly by ``self.bound`` after each
        batch. A composite number has a prime factor no greater than sqrt(n),
        so the direct prime check finds it after at most ceil(sqrt(n)/B)
        stages. Each stage can examine at most the sum of all pass budgets.
        """
        root_bound = (
            root_bound if root_bound is not None else integer_ceil_sqrt(number)
        )
        if max_total_convergents is None:
            max_stages = (root_bound + self.bound - 1) // self.bound
            stage_budget = (
                self.max_iterations * self.max_attempts * (self.max_attempts + 1) // 2
            )
            max_total_convergents = max_stages * stage_budget
        remaining = max(0, max_total_convergents - completed_convergents)
        if remaining == 0 or base_size <= 0:
            return None
        return estimate_log10_seconds(
            remaining,
            measured_seconds,
            measured_convergents,
            complexity_scale_log10=(
                log10(root_bound + 1) - log10(base_size)
            ),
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
        max_total_convergents: int = 0,
        root_bound: int = 0,
        operation_stats: list[float | int] | None = None,
    ) -> tuple[
        list[int], list[tuple[int, int]], list[SmoothRelation],
        int | None, int | None, int | None, int, bool, bool
    ]:
        base = base if base is not None else factor_base(number, bound)
        if known_relation_lefts is None:
            known_relation_lefts = set()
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
                operation_started = perf_counter()
                exponents = factor_over_base(value, base)
                if operation_stats is not None:
                    operation_stats[0] += perf_counter() - operation_started
                    operation_stats[1] += 1
                if exponents is not None:
                    relations.append(SmoothRelation(numerator, value, tuple(exponents)))
                if progress_bar is not None:
                    progress_bar.update(1)
                    if operation_stats is not None:
                        progress_bar.set_complexity_eta_log10_seconds(
                            self._estimate_worst_case_eta_log10_seconds(
                                number,
                                progress_bar.n,
                                operation_stats[0],
                                operation_stats[1],
                                len(base),
                                root_bound=root_bound,
                                max_total_convergents=max_total_convergents,
                            )
                        )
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
        print(format_factor_base_history(
            result.base_history,
            lambda bound: factor_base(result.number, bound),
        ))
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
        print("Dependencies: GF(2).")
        print(f"s = {format_integer(result.s) if result.s is not None else None}")
        print(f"t = {format_integer(result.t) if result.t is not None else None}")
        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {format_integer(result.number)} = "
                  f"{format_integer(result.factor)} * "
                  f"{format_integer(result.number // result.factor)}")
            print("Conclusion: factor found by trial division." if result.s is None
                  else "Conclusion: factor found via gcd(s ± t, n).")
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

    def _print_remaining_estimate(self, result: ContinuedFractionResult) -> None:
        target = len(result.factor_base) + 8
        found = len(result.relations)
        estimate = estimate_smooth_relation_eta(result.elapsed, found, target)
        print(f"Smooth relations: {found}/{target}.")
        worst_case_eta = self._estimate_worst_case_eta_log10_seconds(
            result.number,
            result.convergents_examined,
            result.main_operation_elapsed,
            result.main_operation_count,
            len(result.factor_base),
        )
        print(
            "Worst-case factor ETA (trial-division fallback, "
            f"O((sqrt(n)/B)*I*A^2) convergent checks): "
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
