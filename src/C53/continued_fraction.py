"""Continued-fraction factorisation (CFRAC) for odd composite integers."""

from dataclasses import dataclass
from time import perf_counter

from .factorization_common import (
    SmoothRelation, factor_base, factor_from_relations, factor_over_base, integer_sqrt,
    primes_up_to,
)


@dataclass(frozen=True)
class ContinuedFractionResult:
    number: int
    factor: int | None
    factor_base: tuple[int, ...]
    convergents: tuple[tuple[int, int], ...]
    relations: tuple[SmoothRelation, ...]
    s: int | None
    t: int | None
    elapsed: float
    status: str


class ContinuedFractionFactorization:
    """Use convergents of sqrt(n) to obtain smooth quadratic relations."""

    def __init__(self, bound: int = 100, max_iterations: int = 50_000):
        if bound < 2 or max_iterations < 1:
            raise ValueError("bound must be at least 2 and max_iterations must be positive")
        self.bound = bound
        self.max_iterations = max_iterations

    def factor(self, number: int) -> ContinuedFractionResult:
        if number < 2:
            raise ValueError("number must be at least 2")
        started = perf_counter()
        if number % 2 == 0:
            return ContinuedFractionResult(number, 2, (2,), (), (), None, None, perf_counter() - started, "success")
        for prime in primes_up_to(self.bound):
            if 1 < prime < number and number % prime == 0:
                return ContinuedFractionResult(number, prime, (prime,), (), (), None, None, perf_counter() - started, "success")
        root = integer_sqrt(number)
        if root * root == number:
            return ContinuedFractionResult(number, root, (), (), (), root, root, perf_counter() - started, "success")
        base = factor_base(number, self.bound)
        relations: list[SmoothRelation] = []
        convergents: list[tuple[int, int]] = []
        # m, d, a are the usual continued-fraction state for sqrt(n).
        m, denominator, term = 0, 1, root
        prev2_num, prev_num = 0, 1
        prev2_den, prev_den = 1, 0
        target = len(base) + 8
        for _ in range(self.max_iterations):
            numerator = term * prev_num + prev2_num
            convergent_denominator = term * prev_den + prev2_den
            prev2_num, prev_num = prev_num, numerator
            prev2_den, prev_den = prev_den, convergent_denominator
            m = denominator * term - m
            denominator = (number - m * m) // denominator
            if denominator == 0:
                break
            term = (root + m) // denominator
            # numerator² - n*denominator² is a small signed complete quotient.
            value = numerator * numerator - number * convergent_denominator * convergent_denominator
            convergents.append((numerator, numerator * numerator % number))
            exponents = factor_over_base(value, base)
            if exponents is not None:
                relations.append(SmoothRelation(numerator % number, value, tuple(exponents)))
                if len(relations) >= target:
                    factor, s, t = factor_from_relations(number, base, relations)
                    if factor is not None:
                        return ContinuedFractionResult(number, factor, tuple(base), tuple(convergents), tuple(relations), s, t, perf_counter() - started, "success")
        return ContinuedFractionResult(number, None, tuple(base), tuple(convergents), tuple(relations), None, None, perf_counter() - started, "not_found")


def continued_fraction_factor(number: int, bound: int = 100, max_iterations: int = 50_000) -> int:
    result = ContinuedFractionFactorization(bound, max_iterations).factor(number)
    if result.factor is None:
        raise RuntimeError("continued-fraction method did not find a factor")
    return result.factor
