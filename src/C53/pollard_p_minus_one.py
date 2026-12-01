"""Pollard's p-1 integer factorisation method."""

from dataclasses import dataclass
from random import Random
from time import perf_counter

from .factorization_algorithm import FactorizationAlgorithm, format_sequence
from .factorization_common import primes_up_to
from .gcd import ExtendedEuclidAlgorithm


@dataclass(frozen=True)
class PollardPMinusOneAttempt:
    base: int
    exponents: tuple[int, ...]
    initial_divisor: int
    divisor: int
    elapsed: float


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
    """Pollard p-1 factoriser using the exponents from algorithm 6.2."""

    def __init__(
        self,
        bound: int = 10_000,
        bases: tuple[int, ...] = (2, 3, 5, 7, 11),
        max_attempts: int = 100,
        seed: int = 53,
    ):
        if bound < 2 or not bases or max_attempts < 1:
            raise ValueError("bound and max_attempts must be positive; bases must not be empty")
        self.bound = bound
        self.bases = bases
        self.max_attempts = max_attempts
        self.seed = seed

    def factor(self, number: int) -> PollardPMinusOneResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number in (2, 3):
            return PollardPMinusOneResult(
                number, None, self.bound, (), (), perf_counter() - started, "prime",
            )
        if number % 2 == 0:
            return PollardPMinusOneResult(number, 2, self.bound, (2,), (), perf_counter() - started, "success")
        primes = primes_up_to(self.bound)
        exponents = tuple(self._rounded_logarithm(number, prime) for prime in primes)
        attempts: list[PollardPMinusOneAttempt] = []
        rng = Random(self.seed)
        used_bases: set[int] = set()
        configured_bases = tuple(dict.fromkeys(
            base % number for base in self.bases if 2 <= base % number <= number - 2
        ))
        for attempt_index in range(self.max_attempts):
            if attempt_index < len(configured_bases):
                base = configured_bases[attempt_index]
            else:
                if len(used_bases) >= number - 3:
                    break
                base = rng.randrange(2, number - 1)
                while base in used_bases:
                    base = rng.randrange(2, number - 1)
            used_bases.add(base)
            attempt_started = perf_counter()
            initial_divisor = ExtendedEuclidAlgorithm.get_gcd(base, number)
            if 1 < initial_divisor < number:
                attempts.append(PollardPMinusOneAttempt(
                    base, exponents, initial_divisor, initial_divisor,
                    perf_counter() - attempt_started,
                ))
                return PollardPMinusOneResult(number, initial_divisor, self.bound, tuple(primes), tuple(attempts), perf_counter() - started, "success")
            value = base % number
            for prime, exponent in zip(primes, exponents):
                power = prime ** exponent
                value = pow(value, power, number)
            divisor = ExtendedEuclidAlgorithm.get_gcd(abs(value - 1), number)
            attempts.append(PollardPMinusOneAttempt(
                base, exponents, initial_divisor, divisor,
                perf_counter() - attempt_started,
            ))
            if 1 < divisor < number:
                return PollardPMinusOneResult(number, divisor, self.bound, tuple(primes), tuple(attempts), perf_counter() - started, "success")
        return PollardPMinusOneResult(number, None, self.bound, tuple(primes), tuple(attempts), perf_counter() - started, "not_found")

    def print_report(self, result: PollardPMinusOneResult) -> None:
        print("=" * 78)
        print("POLLARD P-1 METHOD")
        print(f"n = {result.number}")
        print(f"Factor base B ({len(result.factor_base)} elements): {format_sequence(result.factor_base)}")
        if result.attempts:
            exponents = result.attempts[0].exponents
            pairs = list(zip(result.factor_base, exponents))
            print(f"Pairs (p_i, l_i): {format_sequence(pairs)}")
        print("Iteration: d0 = gcd(a, n); a <- a^(p_i^l_i) mod n; d = gcd(a - 1, n)")
        for index, attempt in enumerate(result.attempts, 1):
            print(
                f"Attempt {index}: a = {attempt.base}, gcd(a, n) = {attempt.initial_divisor}, "
                f"gcd(a - 1, n) = {attempt.divisor}, time = {attempt.elapsed:.6f} s"
            )
        self._print_summary(result)

    @staticmethod
    def _print_summary(result: PollardPMinusOneResult) -> None:
        print(f"Status: {result.status}")
        print(f"Attempts: {len(result.attempts)}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
            print("Conclusion: a non-trivial gcd was found.")
        else:
            print("Conclusion: no non-trivial divisor was found for the tested bases.")
            if result.attempts and result.elapsed > 0:
                rate = len(result.attempts) / result.elapsed
                remaining_bases = max(0, result.number - 3 - len(result.attempts))
                estimated_seconds = remaining_bases / rate
                print(f"Measured speed: {rate:.2f} bases/s.")
                print(
                    "Estimated remaining time for exhaustive testing of all "
                    f"a in [2, n - 2]: {estimated_seconds:.3e} s."
                )
                print("This is an upper-bound estimate; Pollard p-1 is probabilistic.")
        print("=" * 78)

    @staticmethod
    def _rounded_logarithm(number: int, prime: int) -> int:
        """Return ``round(log(number) / log(prime))`` using only integers."""
        exponent = 0
        power = 1
        while power * prime <= number:
            power *= prime
            exponent += 1

        # The fractional part of log_p(number) is at least 1/2 precisely
        # when number² >= p^(2 * exponent + 1).  The equality case cannot
        # occur for a prime p, but this condition also gives round-half-up.
        if number * number >= power * power * prime:
            exponent += 1
        return exponent


def pollard_p_minus_one_factor(
    number: int, bound: int = 10_000, max_attempts: int = 100,
) -> int:
    """Return one factor or raise RuntimeError when stage one does not succeed."""
    result = PollardPMinusOne(bound, max_attempts=max_attempts).factor(number)
    if result.factor is None:
        raise RuntimeError("Pollard p-1 did not find a factor")
    return result.factor
