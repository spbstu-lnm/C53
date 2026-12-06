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
    initial_divisor: int
    divisor: int
    elapsed: float
    bound: int = 0


@dataclass(frozen=True)
class PollardPMinusOneResult:
    number: int
    factor: int | None
    bound: int
    factor_base: tuple[int, ...]
    attempts: tuple[PollardPMinusOneAttempt, ...]
    elapsed: float
    status: str


class PollardPMinusOne(FactorizationAlgorithm[PollardPMinusOneResult]):
    """Pollard p-1 with increasing bounds and independently sampled bases."""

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
            return PollardPMinusOneResult(number, None, self.bound, (), (), perf_counter() - started, "prime")
        if number % 2 == 0:
            return PollardPMinusOneResult(number, 2, self.bound, (2,), (), perf_counter() - started, "success")

        if is_probable_prime(number):
            return PollardPMinusOneResult(number, None, self.bound, (), (), perf_counter() - started, "prime")

        rng = Random(self.seed)
        attempts: list[PollardPMinusOneAttempt] = []
        configured = tuple(dict.fromkeys(base % number for base in self.bases if 2 <= base % number <= number - 2))
        current_bound = self.bound
        base_index = 0
        attempts_per_bound = max(3, min(12, self.max_attempts // 12 or 1))
        full_gcd_failures = 0
        progress_bar = create_progress_bar(
            total=attempts_per_bound,
            desc="Pollard p-1",
            unit="base",
            enabled=self.progress,
        )

        try:
            while True:
                primes = primes_up_to(current_bound)
                exponents = tuple(self._prime_power_exponent(current_bound, prime) for prime in primes)
                stage_exponent = 1
                for prime, exponent in zip(primes, exponents):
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
                        # Sample with replacement: tiny composite inputs have a
                        # finite base space, so rejecting every repeated base can
                        # otherwise leave the search stuck in the sampler.
                        base = rng.randrange(2, number - 1)

                    progress_bar.set_attempt(len(attempts) + 1)
                    progress_bar.set_eta_work_remaining(None)
                    attempt_started = perf_counter()
                    initial_divisor = ExtendedEuclidAlgorithm.get_gcd(base, number)
                    if 1 < initial_divisor < number:
                        attempts.append(
                            PollardPMinusOneAttempt(
                                base, exponents, initial_divisor, initial_divisor,
                                perf_counter() - attempt_started, current_bound,
                            )
                        )
                        stage_attempts += 1
                        progress_bar.update(1)
                        return PollardPMinusOneResult(
                            number, initial_divisor, current_bound, tuple(primes),
                            tuple(attempts), perf_counter() - started, "success",
                        )

                    value = pow(base, stage_exponent, number)
                    divisor = ExtendedEuclidAlgorithm.get_gcd(abs(value - 1), number)
                    attempts.append(
                        PollardPMinusOneAttempt(
                            base, exponents, initial_divisor, divisor,
                            perf_counter() - attempt_started, current_bound,
                        )
                    )
                    stage_attempts += 1
                    progress_bar.update(1)
                    progress_bar.set_postfix(
                        B=current_bound,
                        bases=len(attempts),
                        batch_progress=f"{stage_attempts}/{attempts_per_bound}",
                        full_gcds=full_gcd_failures,
                        eta_model="unknown p-1 smoothness",
                    )

                    if 1 < divisor < number:
                        return PollardPMinusOneResult(
                            number, divisor, current_bound, tuple(primes),
                            tuple(attempts), perf_counter() - started, "success",
                        )

                    if divisor == number:
                        full_gcd_failures += 1
                    else:
                        full_gcd_failures = 0

                    if full_gcd_failures >= 3:
                        # Repeated gcd == n means this parameter batch is not
                        # distinguishing the factors. End it early and retune B;
                        # Pollard p-1 never delegates the search to another method.
                        progress_bar.set_postfix(
                            bases=len(attempts),
                            full_gcds=full_gcd_failures,
                            action="decrease B",
                        )
                        break

                # max_bound is the first expansion ceiling, not a dead end:
                # if stage one still fails, continue growing B in later rounds.
                if full_gcd_failures >= 3:
                    # If both factors repeatedly divide the stage-one result,
                    # back off B to search for a bound that smooths only one p-1.
                    next_bound = max(2, int(current_bound * 0.75))
                    if next_bound == current_bound:
                        next_bound = max(current_bound + 1, int(current_bound * self.growth))
                else:
                    # gcd == 1 indicates that a larger smoothness bound may help.
                    next_bound = (
                        min(self.max_bound, max(current_bound + 1, int(current_bound * self.growth)))
                        if current_bound < self.max_bound
                        else max(current_bound + 1, int(current_bound * self.growth))
                    )
                current_bound = next_bound
                progress_bar.add_budget(attempts_per_bound)
                full_gcd_failures = 0
        finally:
            progress_bar.close()

    def print_report(self, result: PollardPMinusOneResult) -> None:
        print("=" * 78)
        print("POLLARD P-1 METHOD")
        print(f"n = {result.number}")
        print(f"Final factor base B ({len(result.factor_base)} elements): {format_sequence(result.factor_base)}")
        print(f"Bounds visited: {tuple(sorted({attempt.bound for attempt in result.attempts}))}")
        print("Iteration: d0 = gcd(a, n); a <- a^(p_i^l_i) mod n; d = gcd(a - 1, n)")
        for index, attempt in enumerate(result.attempts, 1):
            print(f"Attempt {index}: B = {attempt.bound}, a = {attempt.base}, gcd(a, n) = {attempt.initial_divisor}, gcd(a - 1, n) = {attempt.divisor}, time = {attempt.elapsed:.6f} s")
        print(f"Status: {result.status}")
        print(f"Attempts: {len(result.attempts)}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            print("Conclusion: a non-trivial gcd was found.")
        else:
            print("No non-trivial divisor was found within the configured bounds and attempts; this does not prove primality.")
        print("=" * 78)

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
