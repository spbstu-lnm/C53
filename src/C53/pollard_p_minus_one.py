"""Pollard's p-1 integer factorisation method."""

from dataclasses import dataclass
from time import perf_counter

from .factorization_common import primes_up_to
from .gcd import ExtendedEuclidAlgorithm


@dataclass(frozen=True)
class PollardPMinusOneAttempt:
    base: int
    exponents: tuple[int, ...]
    divisor: int


@dataclass(frozen=True)
class PollardPMinusOneResult:
    number: int
    factor: int | None
    bound: int
    factor_base: tuple[int, ...]
    attempts: tuple[PollardPMinusOneAttempt, ...]
    elapsed: float
    status: str


class PollardPMinusOne:
    """Pollard p-1 factoriser using the exponents from algorithm 6.2."""

    def __init__(self, bound: int = 10_000, bases: tuple[int, ...] = (2, 3, 5, 7, 11)):
        if bound < 2 or not bases:
            raise ValueError("bound must be at least 2 and bases must not be empty")
        self.bound = bound
        self.bases = bases

    def factor(self, number: int) -> PollardPMinusOneResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return PollardPMinusOneResult(number, 2, self.bound, (2,), (), perf_counter() - started, "success")
        primes = primes_up_to(self.bound)
        exponents = tuple(self._rounded_logarithm(number, prime) for prime in primes)
        attempts: list[PollardPMinusOneAttempt] = []
        for base in self.bases:
            value = base % number
            for prime, exponent in zip(primes, exponents):
                power = prime ** exponent
                value = pow(value, power, number)
            divisor = ExtendedEuclidAlgorithm.get_gcd(abs(value - 1), number)
            attempts.append(PollardPMinusOneAttempt(base, exponents, divisor))
            if 1 < divisor < number:
                return PollardPMinusOneResult(number, divisor, self.bound, tuple(primes), tuple(attempts), perf_counter() - started, "success")
        return PollardPMinusOneResult(number, None, self.bound, tuple(primes), tuple(attempts), perf_counter() - started, "not_found")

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


def pollard_p_minus_one_factor(number: int, bound: int = 10_000) -> int:
    """Return one factor or raise RuntimeError when stage one does not succeed."""
    result = PollardPMinusOne(bound).factor(number)
    if result.factor is None:
        raise RuntimeError("Pollard p-1 did not find a factor")
    return result.factor
