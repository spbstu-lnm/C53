"""A small, transparent quadratic sieve implementation."""

from dataclasses import dataclass
from time import perf_counter

from .factorization_common import (
    SmoothRelation, factor_base, factor_from_relations, factor_over_base, integer_ceil_sqrt,
    primes_up_to,
)


@dataclass(frozen=True)
class QuadraticSieveResult:
    number: int
    factor: int | None
    factor_base: tuple[int, ...]
    interval: tuple[int, int]
    relations: tuple[SmoothRelation, ...]
    s: int | None
    t: int | None
    elapsed: float
    status: str


class QuadraticSieve:
    """Factor a number using x² - n values and GF(2) elimination."""

    def __init__(self, bound: int = 100, interval: int = 20_000):
        if bound < 2 or interval < 1:
            raise ValueError("bound must be at least 2 and interval must be positive")
        self.bound = bound
        self.interval = interval

    def factor(self, number: int) -> QuadraticSieveResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return QuadraticSieveResult(number, 2, (2,), (0, 0), (), None, None, perf_counter() - started, "success")
        for prime in primes_up_to(self.bound):
            if 1 < prime < number and number % prime == 0:
                return QuadraticSieveResult(number, prime, (prime,), (0, 0), (), None, None, perf_counter() - started, "success")
        root = integer_ceil_sqrt(number)
        if root * root == number:
            return QuadraticSieveResult(number, root, (), (root, root), (), root, root, perf_counter() - started, "success")
        base = factor_base(number, self.bound)
        relations: list[SmoothRelation] = []
        target = len(base) + 8
        for offset in range(self.interval):
            x = root + offset
            value = x * x - number
            exponents = factor_over_base(value, base)
            if exponents is not None:
                relations.append(SmoothRelation(x % number, value, tuple(exponents)))
                if len(relations) >= target:
                    factor, s, t = factor_from_relations(number, base, relations)
                    if factor is not None:
                        return QuadraticSieveResult(number, factor, tuple(base), (root, x), tuple(relations), s, t, perf_counter() - started, "success")
        return QuadraticSieveResult(number, None, tuple(base), (root, root + self.interval - 1), tuple(relations), None, None, perf_counter() - started, "not_found")


def quadratic_sieve_factor(number: int, bound: int = 100, interval: int = 20_000) -> int:
    result = QuadraticSieve(bound, interval).factor(number)
    if result.factor is None:
        raise RuntimeError("quadratic sieve did not find a factor")
    return result.factor
