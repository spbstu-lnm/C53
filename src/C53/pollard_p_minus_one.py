"""Pollard's p-1 integer factorisation method with adaptive stage-one bounds."""

from dataclasses import dataclass
from math import log10
from random import Random
from statistics import median
from time import perf_counter

from .factorization_algorithm import FactorizationAlgorithm, format_sequence
from .factorization_common import integer_ceil_sqrt, is_probable_prime, primes_up_to
from .gcd import ExtendedEuclidAlgorithm
from .progress import (
    create_progress_bar, estimate_log10_seconds, format_log10_seconds,
)


@dataclass(frozen=True)
class PollardPMinusOneAttempt:
    base: int
    exponents: tuple[int, ...]
    initial_divisor: int | None
    divisor: int | None
    elapsed: float
    bound: int = 0
    completed: bool = True
    operation_elapsed: float = 0.0


@dataclass(frozen=True)
class PollardPMinusOneResult:
    number: int
    factor: int | None
    bound: int
    factor_base: tuple[int, ...]
    attempts: tuple[PollardPMinusOneAttempt, ...]
    elapsed: float
    status: str
    initial_bound: int = 0
    bounds_visited: tuple[int, ...] = ()
    attempts_per_bound: int = 0
    bound_changes: tuple[tuple[int, int, str], ...] = ()
    base_history: tuple[tuple[int, int, int | None], ...] = ()


@dataclass(frozen=True)
class PollardPMinusOneTimeEstimate:
    """Measured per-base and next-batch cost at the current stage-one bound."""

    bit_length: int
    complexity_units: int
    seconds_per_attempt: float | None
    batch_seconds: float | None
    calibration_attempts: int


class PollardPMinusOne(FactorizationAlgorithm[PollardPMinusOneResult]):
    """Pollard p-1 with adaptive bounds and independently sampled bases."""

    def __init__(
        self,
        bound: int = 1_000,
        bases: tuple[int, ...] = (2, 3, 5, 7, 11),
        max_attempts: int = 100,
        seed: int = 53,
        *,
        max_bound: int | None = None,
        growth: float = 2.0,
        progress: bool | None = None,
    ):
        if bound < 2 or not bases or max_attempts < 1:
            raise ValueError("bound and max_attempts must be positive; bases must not be empty")
        if growth <= 1:
            raise ValueError("growth must be greater than one")
        self.bound = bound
        self.max_bound = max_bound if max_bound is not None else max(bound, 1_000_000)
        if self.max_bound < bound:
            raise ValueError("max_bound must not be smaller than bound")
        self.bases = bases
        self.max_attempts = max_attempts
        self.seed = seed
        self.growth = growth
        self.progress = progress

    def factor(self, number: int) -> PollardPMinusOneResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number in (2, 3):
            return self._result(number, None, self.bound, (), (), started, "prime", ())
        if number % 2 == 0:
            return self._result(number, 2, self.bound, (2,), (), started, "success", (self.bound,))

        if is_probable_prime(number):
            return self._result(number, None, self.bound, (), (), started, "prime", ())

        rng = Random(self.seed)
        attempts: list[PollardPMinusOneAttempt] = []
        configured = tuple(
            dict.fromkeys(base % number for base in self.bases if 2 <= base % number <= number - 2)
        )
        current_bound = self.bound
        current_primes: list[int] = []
        bounds_visited: list[int] = []
        bound_history: list[tuple[int, int, int | None]] = []
        bound_changes: list[tuple[int, int, str]] = []
        base_index = 0
        attempts_per_bound = max(3, min(12, self.max_attempts // 12 or 1))
        full_gcd_failures = 0
        current_attempt_started: float | None = None
        current_base: int | None = None
        current_exponents: tuple[int, ...] = ()
        current_initial_divisor: int | None = None
        progress_bar = create_progress_bar(
            total=attempts_per_bound,
            desc="Pollard p-1",
            unit="base",
            enabled=self.progress,
        )

        try:
            while True:
                current_primes = primes_up_to(current_bound)
                if not bounds_visited or bounds_visited[-1] != current_bound:
                    bounds_visited.append(current_bound)
                    bound_history.append((
                        current_bound,
                        len(current_primes),
                        current_primes[-1] if current_primes else None,
                    ))
                exponents = tuple(
                    self._prime_power_exponent(current_bound, prime)
                    for prime in current_primes
                )
                stage_exponent = 1
                for prime, exponent in zip(current_primes, exponents):
                    stage_exponent *= prime ** exponent

                progress_bar.set_description(
                    f"B={current_bound:,}; batch={attempts_per_bound} bases"
                )
                stage_attempts = 0
                while stage_attempts < attempts_per_bound:
                    if base_index < len(configured):
                        base = configured[base_index]
                        base_index += 1
                    else:
                        # Sampling with replacement avoids an infinite sampler
                        # when a small composite has a finite base space.
                        base = rng.randrange(2, number - 1)

                    progress_bar.set_attempt(len(attempts) + 1)
                    progress_bar.set_eta_work_remaining(None)
                    current_attempt_started = perf_counter()
                    current_base = base
                    current_exponents = exponents
                    current_initial_divisor = None
                    initial_divisor = ExtendedEuclidAlgorithm.get_gcd(base, number)
                    current_initial_divisor = initial_divisor

                    if 1 < initial_divisor < number:
                        elapsed = perf_counter() - current_attempt_started
                        attempts.append(
                            PollardPMinusOneAttempt(
                                base, exponents, initial_divisor, initial_divisor,
                                elapsed, current_bound,
                            )
                        )
                        current_attempt_started = None
                        return self._result(
                            number, initial_divisor, current_bound, current_primes,
                            attempts, started, "success", bounds_visited, attempts_per_bound,
                            bound_changes, bound_history,
                        )

                    operation_started = perf_counter()
                    value = pow(base, stage_exponent, number)
                    operation_elapsed = perf_counter() - operation_started
                    divisor = ExtendedEuclidAlgorithm.get_gcd(abs(value - 1), number)
                    elapsed = perf_counter() - current_attempt_started
                    attempts.append(
                        PollardPMinusOneAttempt(
                            base, exponents, initial_divisor, divisor, elapsed, current_bound,
                            operation_elapsed=operation_elapsed,
                        )
                    )
                    current_attempt_started = None
                    current_base = None
                    stage_attempts += 1
                    progress_bar.update(1)
                    progress_bar.set_complexity_eta_log10_seconds(
                        self._estimate_factor_eta_log10_seconds(number, attempts)
                    )
                    estimate = self._estimate_attempt_cost(
                        number, current_bound, attempts, attempts_per_bound
                    )
                    # There is no defensible per-input estimate for the number
                    # of bases needed; keep the factor ETA explicitly unavailable.
                    progress_bar.set_eta_work_remaining(None)
                    progress_bar.set_postfix(
                        B=current_bound,
                        bases=len(attempts),
                        batch_progress=f"{stage_attempts}/{attempts_per_bound}",
                        full_gcds=full_gcd_failures,
                        base_time=(
                            f"{estimate.seconds_per_attempt:.3e}s"
                            if estimate.seconds_per_attempt is not None else "n/a"
                        ),
                        batch_time=(
                            f"{estimate.batch_seconds:.3e}s"
                            if estimate.batch_seconds is not None else "n/a"
                        ),
                    )

                    if 1 < divisor < number:
                        return self._result(
                            number, divisor, current_bound, current_primes,
                            attempts, started, "success", bounds_visited, attempts_per_bound,
                            bound_changes, bound_history,
                        )

                    if divisor == number:
                        full_gcd_failures += 1
                    else:
                        full_gcd_failures = 0

                    if full_gcd_failures >= 3:
                        progress_bar.set_postfix(
                            bases=len(attempts),
                            full_gcds=full_gcd_failures,
                            action="decrease B",
                        )
                        break

                previous_bound = current_bound
                if full_gcd_failures >= 3:
                    # Repeated gcd == n suggests both p-1 values are smooth
                    # under this exponent. Back off and try a separating bound.
                    next_bound = max(2, int(current_bound * 0.75))
                    if next_bound == current_bound:
                        next_bound = max(current_bound + 1, int(current_bound * self.growth))
                    reason = "3 consecutive gcd=n results"
                else:
                    # gcd == 1: a larger smoothness bound may be needed.
                    next_bound = (
                        min(self.max_bound, max(current_bound + 1, int(current_bound * self.growth)))
                        if current_bound < self.max_bound
                        else max(current_bound + 1, int(current_bound * self.growth))
                    )
                    reason = "batch without a factor"
                current_bound = next_bound
                bound_changes.append((previous_bound, current_bound, reason))
                progress_bar.add_budget(attempts_per_bound)
                full_gcd_failures = 0
        except KeyboardInterrupt:
            if current_attempt_started is not None and current_base is not None:
                attempts.append(
                    PollardPMinusOneAttempt(
                        current_base,
                        current_exponents,
                        current_initial_divisor,
                        None,
                        perf_counter() - current_attempt_started,
                        current_bound,
                        False,
                    )
                )
            return self._result(
                number, None, current_bound, current_primes, attempts,
                started, "interrupted", bounds_visited, attempts_per_bound,
                bound_changes, bound_history,
            )
        finally:
            progress_bar.close()

    @staticmethod
    def _result(
        number: int,
        factor: int | None,
        bound: int,
        factor_base: tuple[int, ...] | list[int],
        attempts: list[PollardPMinusOneAttempt] | tuple[PollardPMinusOneAttempt, ...],
        started: float,
        status: str,
        bounds_visited: list[int] | tuple[int, ...],
        attempts_per_bound: int = 0,
        bound_changes: list[tuple[int, int, str]] | tuple[tuple[int, int, str], ...] = (),
        base_history: list[tuple[int, int, int | None]] | tuple[tuple[int, int, int | None], ...] = (),
    ) -> PollardPMinusOneResult:
        return PollardPMinusOneResult(
            number=number,
            factor=factor,
            bound=bound,
            factor_base=tuple(factor_base),
            attempts=tuple(attempts),
            elapsed=perf_counter() - started,
            status=status,
            initial_bound=bound if not bounds_visited else bounds_visited[0],
            bounds_visited=tuple(bounds_visited),
            attempts_per_bound=attempts_per_bound,
            bound_changes=tuple(bound_changes),
            base_history=tuple(base_history),
        )

    def print_report(self, result: PollardPMinusOneResult) -> None:
        print("=" * 78)
        print("POLLARD P-1 METHOD")
        print(f"n = {result.number}")
        print(f"Initial bound B: {result.initial_bound}")
        print(f"Bounds visited: {format_sequence(result.bounds_visited)}")
        for previous, current, reason in result.bound_changes:
            print(f"Bound change: {previous} -> {current}; reason: {reason}.")

        if result.base_history:
            print("\nPARAMETER HISTORY")
            for index, (bound, count, last) in enumerate(result.base_history, start=1):
                label = "initial" if index == 1 else f"updated stage {index}"
                print(f"\n{label}: B={bound}")
                if count <= 20:
                    primes = primes_up_to(bound)
                    exponents = tuple(
                        (prime, self._prime_power_exponent(bound, prime))
                        for prime in primes
                    )
                    print(f"Factor base ({count} primes): {format_sequence(primes, limit=20)}")
                    print(f"l_i (prime:exponent): {format_sequence(exponents, limit=20)}")
                else:
                    print(f"Factor base: {count} primes; last prime={last}.")
                    last_exponent = self._prime_power_exponent(bound, last) if last else None
                    print(
                        f"l_i values: {count} entries; "
                        f"last=({last}, {last_exponent})."
                    )
        else:
            print("Parameter history: unavailable.")

        print("\nStage-one exponent: M(B) = lcm(1, ..., B).")

        print(f"\nBase attempts: {len(result.attempts)}")
        print("Attempt | B | a | gcd(a,n) | gcd(a^M-1,n) | elapsed | state")
        successful_attempts = []
        for index, attempt in enumerate(result.attempts, start=1):
            state = "interrupted" if not attempt.completed else "completed"
            if (
                (attempt.initial_divisor is not None and 1 < attempt.initial_divisor < result.number)
                or (attempt.divisor is not None and 1 < attempt.divisor < result.number)
            ):
                state = "success"
                successful_attempts.append(attempt)
            print(
                f"{index:>7} | {attempt.bound} | {attempt.base} | "
                f"{attempt.initial_divisor} | {attempt.divisor} | "
                f"{attempt.elapsed:.6f}s | {state}"
            )

        if successful_attempts:
            print("Successful base(s):")
            for attempt in successful_attempts:
                divisor = attempt.divisor if attempt.divisor is not None else attempt.initial_divisor
                print(f"  a={attempt.base}, B={attempt.bound}, gcd={divisor}")

        print(f"\nStatus: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            print("Conclusion: factor found.")
        elif result.status == "interrupted":
            print("Conclusion: interrupted.")
        elif result.status == "prime":
            print("Conclusion: probable prime.")
        else:
            print("Conclusion: no factor found.")

        self._print_remaining_estimate(result)
        print("=" * 78)

    @staticmethod
    def _estimate_attempt_cost(
        number: int,
        bound: int,
        attempts: tuple[PollardPMinusOneAttempt, ...] | list[PollardPMinusOneAttempt],
        attempts_per_bound: int,
    ) -> PollardPMinusOneTimeEstimate:
        """Estimate attempt cost from O(B*k^2) and recent measured runs.

        This deliberately does not estimate the number of attempts to a factor:
        that depends on the actual p-1 and q-1 smoothness of this input.
        """
        bit_length = number.bit_length()
        completed = [
            attempt
            for attempt in attempts
            if attempt.completed
            and attempt.divisor is not None
            and attempt.operation_elapsed > 0
            and attempt.bound >= 2
            and not (
                attempt.initial_divisor is not None
                and 1 < attempt.initial_divisor < number
            )
            and not (1 < attempt.divisor < number)
        ]
        recent = completed[-20:]
        minimum_calibration_attempts = 5

        seconds_per_attempt = None
        batch_seconds = None
        if len(recent) >= minimum_calibration_attempts:
            coefficients = [
                attempt.operation_elapsed / (attempt.bound * bit_length * bit_length)
                for attempt in recent
            ]
            seconds_per_attempt = median(coefficients) * (
                bound * bit_length * bit_length
            )
            batch_seconds = seconds_per_attempt * attempts_per_bound

        return PollardPMinusOneTimeEstimate(
            bit_length=bit_length,
            complexity_units=bound * bit_length * bit_length,
            seconds_per_attempt=seconds_per_attempt,
            batch_seconds=batch_seconds,
            calibration_attempts=len(recent),
        )

    @staticmethod
    def _estimate_factor_eta_log10_seconds(
        number: int,
        attempts: tuple[PollardPMinusOneAttempt, ...] | list[PollardPMinusOneAttempt],
    ) -> float | None:
        """Estimate an exhaustive worst-case base sweep using O(n^2*k^2).

        A base test costs O(B*k^2): log(M(B)) is O(B), and a modular
        multiplication of k-bit operands is bounded by O(k^2).  For a
        deliberately pessimistic bound, use B=n-1 and all n-3 admissible
        bases.  The measured operation is the modular exponentiation itself.
        """
        bit_length = number.bit_length()
        samples = [
            attempt.operation_elapsed / (attempt.bound * bit_length * bit_length)
            for attempt in attempts
            if attempt.completed and attempt.operation_elapsed > 0 and attempt.bound >= 2
        ]
        if not samples:
            return None
        remaining_bases = max(0, number - 3 - len(attempts))
        if remaining_bases == 0:
            return None
        return estimate_log10_seconds(
            remaining_bases,
            median(samples),
            1,
            complexity_scale_log10=log10(number - 1) + 2 * log10(bit_length),
        )

    def _print_remaining_estimate(self, result: PollardPMinusOneResult) -> None:
        if result.factor is not None:
            print("Factor ETA: n/a (factor found).")
            return
        if result.status == "prime":
            print("Factor ETA: n/a (probable prime).")
            return

        estimate = self._estimate_attempt_cost(
            result.number,
            result.bound,
            result.attempts,
            result.attempts_per_bound,
        )
        print("\nATTEMPT COST ESTIMATE")
        print(
            f"Per-base complexity: O(B*k^2), B={result.bound}, "
            f"k={estimate.bit_length}; proxy={estimate.complexity_units:.3e}."
        )
        if estimate.seconds_per_attempt is None:
            print(f"Per-base time: n/a ({estimate.calibration_attempts}/5 samples).")
        else:
            print(
                f"Per-base time: {estimate.seconds_per_attempt:.3e} s "
                f"(median of {estimate.calibration_attempts} attempts)."
            )
            print(
                f"Next batch ({result.attempts_per_bound} bases): "
                f"{estimate.batch_seconds:.3e} s."
            )
        worst_case_eta = self._estimate_factor_eta_log10_seconds(
            result.number, result.attempts
        )
        print(
            "Worst-case factor ETA (exhaustive base sweep, O(n^2*k^2)): "
            f"{format_log10_seconds(worst_case_eta)}."
        )


    @staticmethod
    def _prime_power_exponent(bound: int, prime: int) -> int:
        """Return the largest e for which prime**e <= bound."""
        exponent = 0
        power = prime
        while power <= bound:
            exponent += 1
            power *= prime
        return exponent


def pollard_p_minus_one_factor(
    number: int,
    bound: int = 10_000,
    max_attempts: int = 100,
    *,
    progress: bool | None = None,
) -> int:
    result = PollardPMinusOne(
        bound, max_attempts=max_attempts, progress=progress
    ).factor(number)
    if result.factor is None:
        raise RuntimeError(f"Pollard p-1 did not find a factor (status: {result.status})")
    return result.factor
