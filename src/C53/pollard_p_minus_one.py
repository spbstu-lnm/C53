"""Pollard's p-1 integer factorisation method with adaptive stage-one bounds."""

from dataclasses import dataclass
from random import Random
from time import perf_counter

from .factorization_algorithm import FactorizationAlgorithm, format_sequence
from .factorization_common import is_probable_prime, primes_up_to
from .gcd import ExtendedEuclidAlgorithm
from .progress import create_progress_bar


@dataclass(frozen=True)
class PollardPMinusOneAttempt:
    base: int
    exponents: tuple[int, ...]
    initial_divisor: int | None
    divisor: int | None
    elapsed: float
    bound: int = 0
    completed: bool = True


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

                    value = pow(base, stage_exponent, number)
                    divisor = ExtendedEuclidAlgorithm.get_gcd(abs(value - 1), number)
                    elapsed = perf_counter() - current_attempt_started
                    attempts.append(
                        PollardPMinusOneAttempt(
                            base, exponents, initial_divisor, divisor, elapsed, current_bound,
                        )
                    )
                    current_attempt_started = None
                    current_base = None
                    stage_attempts += 1
                    progress_bar.update(1)
                    progress_bar.set_postfix(
                        B=current_bound,
                        bases=len(attempts),
                        batch_progress=f"{stage_attempts}/{attempts_per_bound}",
                        full_gcds=full_gcd_failures,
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
                    reason = "decreased after three consecutive gcd(a^M-1,n)=n results"
                else:
                    # gcd == 1: a larger smoothness bound may be needed.
                    next_bound = (
                        min(self.max_bound, max(current_bound + 1, int(current_bound * self.growth)))
                        if current_bound < self.max_bound
                        else max(current_bound + 1, int(current_bound * self.growth))
                    )
                    reason = "increased after a batch without a non-trivial gcd"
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
        print(f"Bounds visited: {result.bounds_visited}")
        for previous, current, reason in result.bound_changes:
            print(f"Bound change: {previous} -> {current}; reason: {reason}.")
        if result.base_history:
            print("Factor-base history (bound, prime count, last prime):")
            for index, (bound, count, last) in enumerate(result.base_history):
                label = "initial" if index == 0 else "updated"
                if count <= 20:
                    print(f"{label} base at B={bound}: "
                          f"{format_sequence(primes_up_to(bound), limit=20)}")
                else:
                    print(f"{label} base at B={bound}: {count} primes; last={last}")
            print(f"Final factor base B={result.bound} ({len(result.factor_base)} primes): "
                  f"{format_sequence(result.factor_base, limit=20)}")
            final_exponents = tuple(
                (prime, self._prime_power_exponent(result.bound, prime))
                for prime in result.factor_base
            )
            print(f"Final-stage l_i (prime:exponent): {format_sequence(final_exponents)}")
        elif result.status == "interrupted":
            print("The initial prime base was not fully constructed before interruption.")
        else:
            print("Stage one was not run because an input shortcut or primality precheck applied.")
        print("Stage-one exponent: M(B) = product(p_i ** l_i), "
              "where l_i = floor(log_p_i(B)).")
        print("Base-selection changes: gcd = 1 -> increase B; repeated gcd = n -> "
              "decrease B to seek a separating smoothness bound.")

        print(f"Base attempts: {len(result.attempts)}")
        print("Attempt | B | a | gcd(a,n) | gcd(a^M-1,n) | elapsed | l_i (prime:exponent)")
        for index, attempt in self._sample_attempts(result.attempts):
            exponents = tuple(zip(
                primes_up_to(attempt.bound)[:len(attempt.exponents)],
                attempt.exponents,
            ))
            print(
                f"{index:>7} | {attempt.bound} | {attempt.base} | "
                f"{attempt.initial_divisor} | {attempt.divisor} | "
                f"{attempt.elapsed:.6f}s | {format_sequence(exponents)}"
                + ("" if attempt.completed else " [interrupted during this base]")
            )

        print(f"Status: {result.status}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            print("Conclusion: a non-trivial gcd was found.")
        elif result.status == "interrupted":
            print("Conclusion: interrupted by the user; the attempts above are the completed "
                  "and partially completed base runs retained at interruption.")
        else:
            print("No non-trivial divisor was found; this does not prove primality.")

        self._print_remaining_estimate(result)
        print("=" * 78)

    @staticmethod
    def _sample_attempts(
        attempts: tuple[PollardPMinusOneAttempt, ...],
    ) -> list[tuple[int, PollardPMinusOneAttempt]]:
        indexed = list(enumerate(attempts, 1))
        if len(indexed) <= 10:
            return indexed
        return indexed[:5] + indexed[-5:]

    def _print_remaining_estimate(self, result: PollardPMinusOneResult) -> None:
        completed = [attempt for attempt in result.attempts if attempt.completed]
        current_stage = [attempt for attempt in completed if attempt.bound == result.bound]
        sample = current_stage or completed
        if sample:
            average = sum(attempt.elapsed for attempt in sample) / len(sample)
            qualifier = "at the final B" if current_stage else "across completed stages"
            print(f"Measured speed {qualifier}: {1 / average:.2f} base attempts/s.")
            if result.attempts_per_bound:
                next_batch_time = average * result.attempts_per_bound
                print(
                    f"Estimated time for the next batch "
                    f"({result.attempts_per_bound} bases at the current stage): "
                    f"{next_batch_time:.3f} s."
                )
        else:
            print("Measured base-attempt speed: unavailable (no completed base run).")
        print(
            "Estimated time to find a factor: unavailable. The success probability "
            "depends on the unknown smoothness of p-1 for the non-trivial factors; "
            "the stage-one complexity per base grows with log(M(B)) = Theta(B), "
            "but this does not determine how many bases or bounds are required."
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
