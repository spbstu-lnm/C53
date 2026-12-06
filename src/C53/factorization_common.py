"""Shared primitives for integer factorisation methods.

The module deliberately uses integer-only algorithms.  It keeps the method
modules small and, unlike floating-point square roots, works for arbitrarily
large Python integers.
"""

from dataclasses import dataclass

from .gcd import ExtendedEuclidAlgorithm


def integer_sqrt(number: int) -> int:
    """Return ``floor(sqrt(number))`` without floating-point arithmetic."""
    if number < 0:
        raise ValueError("square root is undefined for a negative number")
    if number < 2:
        return number
    estimate = 1 << ((number.bit_length() + 1) // 2)
    while True:
        next_estimate = (estimate + number // estimate) // 2
        if next_estimate >= estimate:
            return estimate
        estimate = next_estimate


def integer_ceil_sqrt(number: int) -> int:
    root = integer_sqrt(number)
    return root if root * root == number else root + 1


def primes_up_to(limit: int) -> list[int]:
    """Produce primes no greater than ``limit`` using a compact sieve."""
    if limit < 2:
        return []
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for candidate in range(2, integer_sqrt(limit) + 1):
        if sieve[candidate]:
            sieve[candidate * candidate : limit + 1 : candidate] = (
                b"\x00" * (((limit - candidate * candidate) // candidate) + 1)
            )
    return [value for value in range(2, limit + 1) if sieve[value]]


def is_probable_prime(number: int) -> bool:
    """Return whether number passes strong Miller-Rabin probable-prime tests.

    The seven-base set is deterministic for integers below 2**64. Larger
    values are checked against the first 25 prime bases.
    """
    if number < 2:
        return False

    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for prime in small_primes:
        if number == prime:
            return True
        if number % prime == 0:
            return False

    odd_part = number - 1
    powers_of_two = 0
    while odd_part % 2 == 0:
        odd_part //= 2
        powers_of_two += 1

    if number < 1 << 64:
        witnesses = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    else:
        witnesses = tuple(primes_up_to(97))

    for witness in witnesses:
        base = witness % number
        if base in (0, 1):
            continue
        value = pow(base, odd_part, number)
        if value in (1, number - 1):
            continue
        for _ in range(powers_of_two - 1):
            value = value * value % number
            if value == number - 1:
                break
        else:
            return False
    return True


def jacobi_symbol(a: int, n: int) -> int:
    """Return the Jacobi symbol (a/n), where n is positive and odd."""
    if n <= 0 or n % 2 == 0:
        raise ValueError("Jacobi denominator must be a positive odd integer")
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def factor_base(number: int, bound: int) -> list[int]:
    """Return signed factor base suitable for a quadratic congruence."""
    base = [-1]
    for prime in primes_up_to(bound):
        if number % prime == 0:
            continue
        if prime == 2 or jacobi_symbol(number, prime) == 1:
            base.append(prime)
    return base


def factor_over_base(value: int, base: list[int]) -> list[int] | None:
    """Return factor exponents, or ``None`` when value is not base-smooth."""
    if value == 0:
        return None
    exponents = [0] * len(base)
    if value < 0:
        exponents[0] = 1
        value = -value
    for index, prime in enumerate(base[1:], start=1):
        while value % prime == 0:
            value //= prime
            exponents[index] += 1
    return exponents if value == 1 else None


@dataclass(frozen=True)
class SmoothRelation:
    """A congruence ``left² == product(base**exponents) (mod n)``."""

    left: int
    value: int
    exponents: tuple[int, ...]


def dependency_masks(rows: list[list[int]]) -> list[int]:
    """Find non-empty XOR dependencies of parity vectors over GF(2)."""
    pivots: dict[int, tuple[int, int]] = {}
    dependencies: list[int] = []
    for row_index, row in enumerate(rows):
        bits = sum((exponent & 1) << bit for bit, exponent in enumerate(row))
        combination = 1 << row_index
        while bits:
            pivot = bits.bit_length() - 1
            old = pivots.get(pivot)
            if old is None:
                pivots[pivot] = (bits, combination)
                break
            bits ^= old[0]
            combination ^= old[1]
        if not bits and combination:
            dependencies.append(combination)
    return dependencies


def factor_from_relations(
    number: int, base: list[int], relations: list[SmoothRelation]
) -> tuple[int | None, int | None, int | None]:
    """Try GF(2) dependencies and return factor and the report values s, t."""
    for mask in dependency_masks([list(item.exponents) for item in relations]):
        s = 1
        totals = [0] * len(base)

        for index, relation in enumerate(relations):
            if mask >> index & 1:
                s = (s * relation.left) % number
                totals = [a + b for a, b in zip(totals, relation.exponents)]

        if any(total % 2 for total in totals):
            continue

        t = 1
        sign = totals[0] // 2
        if sign % 2:
            t = number - 1

        for prime, exponent in zip(base[1:], totals[1:]):
            t = (t * pow(prime, exponent // 2, number)) % number

        for difference in (s - t, s + t):
            divisor = ExtendedEuclidAlgorithm.get_gcd(abs(difference), number)
            if 1 < divisor < number:
                return divisor, s, t

    return None, None, None
