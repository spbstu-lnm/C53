"""Integer factorization algorithms."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from random import Random
from time import perf_counter

from .factorization_algorithm import FactorizationAlgorithm
from .factorization_common import integer_ceil_sqrt, is_probable_prime
from .gcd import ExtendedEuclidAlgorithm
from .progress import create_progress_bar


@dataclass
class RhoAttempt:
    """Statistics collected during one run with fixed c and k."""

    start: int
    constant: int

    first_steps: list[tuple[int, int, int, int]]
    last_steps: list[tuple[int, int, int, int]]

    divisor: int
    elapsed: float
    iterations: int
    interrupted: bool = False


@dataclass
class PollardRhoResult:
    """Result and report data produced by Pollard's rho method."""

    number: int
    factor: int | None

    attempts: list[RhoAttempt]

    elapsed: float
    status: str
    mapping: str

    @property
    def total_iterations(self) -> int:
        return sum(attempt.iterations for attempt in self.attempts)


def _pollard_rho_attempt(
    number: int,
    start: int,
    constant: int,
    max_iterations: int,
    func: Callable[[int, int], int] | None = None,
    progress_bar=None,
) -> RhoAttempt:
    """Run one Brent-cycle attempt with batched gcd calculations."""
    def f(value: int) -> int:
        if func is not None:
            return func(value, number) % number
        return (value * value + constant) % number

    y = start % number
    divisor = 1
    iterations = 0
    cycle_length = 1
    batch_size = 128
    fallback_start = y
    x = y
    first_steps: list[tuple[int, int, int, int]] = []
    last_steps: deque[tuple[int, int, int, int]] = deque(maxlen=5)
    started_at = perf_counter()
    interrupted = False

    def record(left: int, right: int, gcd_value: int = 1) -> None:
        row = (iterations, left, right, gcd_value)
        if len(first_steps) < 5:
            first_steps.append(row)
        last_steps.append(row)
        if progress_bar is not None:
            progress_bar.update(1)

    try:
        while divisor == 1 and iterations < max_iterations:
            x = y
            for _ in range(cycle_length):
                if iterations >= max_iterations:
                    break
                y = f(y)
                iterations += 1
                record(x, y)

            offset = 0
            while offset < cycle_length and divisor == 1 and iterations < max_iterations:
                fallback_start = y
                product = 1
                batch_end = min(batch_size, cycle_length - offset)
                for _ in range(batch_end):
                    if iterations >= max_iterations:
                        break
                    y = f(y)
                    product = (product * abs(x - y)) % number
                    iterations += 1
                    record(x, y)
                divisor = ExtendedEuclidAlgorithm.get_gcd(product, number)
                if last_steps:
                    row = last_steps[-1]
                    updated = (row[0], row[1], row[2], divisor)
                    last_steps[-1] = updated
                    if first_steps and first_steps[-1][0] == row[0]:
                        first_steps[-1] = updated
                offset += batch_end

            cycle_length *= 2

        # A batched product can hide the useful factor when it contains
        # several zero-divisors. Replay the last batch one difference at a time.
        if divisor == number:
            divisor = 1
            while divisor == 1 and iterations < max_iterations:
                fallback_start = f(fallback_start)
                divisor = ExtendedEuclidAlgorithm.get_gcd(abs(x - fallback_start), number)
                iterations += 1
                record(x, fallback_start, divisor)
    except KeyboardInterrupt:
        interrupted = True

    return RhoAttempt(
        start=start,
        constant=constant,
        iterations=iterations,
        first_steps=first_steps,
        last_steps=list(last_steps),
        divisor=divisor,
        elapsed=perf_counter() - started_at,
        interrupted=interrupted,
    )


def _run_pollard_rho(
    number: int,
    func: Callable[[int, int], int] | None = None,
    *,
    start: int = 2,
    constant: int = 1,
    max_iterations: int = 2_000_000,
    max_attempts: int = 100,
    seed: int = 53,
    progress: bool | None = None,
) -> PollardRhoResult:
    """Find a non-trivial divisor using Pollard's rho method.

    By default, f(x) = (x*x + k) mod n; an optional custom func(x, n)
    may be supplied. If an attempt ends with d=n, or the iteration limit
    is reached, a new initial value is selected. After five failed starts,
    k is changed when the default mapping is used.
    """
    if number < 2:
        raise ValueError("number must be at least 2")
    if start < 0 or constant < 0:
        raise ValueError("start and constant must be non-negative")
    if max_iterations < 1 or max_attempts < 1:
        raise ValueError("iteration and attempt limits must be positive")

    total_started = perf_counter()

    if number in (2, 3):
        return PollardRhoResult(
            number, None, [], perf_counter() - total_started,
            "prime", "f(x) = (x^2 + k) mod n",
        )
    if number % 2 == 0:
        return PollardRhoResult(
            number, 2, [], perf_counter() - total_started,
            "success", "even-input shortcut",
        )

    if is_probable_prime(number):
        return PollardRhoResult(
            number, None, [], perf_counter() - total_started,
            "prime", "Miller-Rabin probable-prime precheck",
        )

    rng = Random(seed)
    attempts: list[RhoAttempt] = []
    current_start = start % number
    current_constant = constant
    failed_starts = 0
    mapping = "custom func(x, n)" if func is not None else "f(x) = (x^2 + k) mod n"
    attempts_in_round = 0
    per_attempt_iterations = max_iterations
    expected_iterations = integer_ceil_sqrt(integer_ceil_sqrt(number))
    progress_bar = create_progress_bar(
        total=per_attempt_iterations * max_attempts,
        desc="Pollard rho",
        unit="iter",
        enabled=progress,
    )
    progress_bar.set_eta_work_remaining(expected_iterations)

    try:
        while True:
            current_attempt = len(attempts) + 1
            progress_bar.set_attempt(current_attempt)
            progress_bar.set_description(f"attempt {current_attempt}")
            progress_bar.set_postfix(
                budget=per_attempt_iterations,
                total_iterations=sum(item.iterations for item in attempts),
                eta_model="balanced semiprime O(n^1/4)",
            )
            attempt = _pollard_rho_attempt(
                number,
                current_start,
                current_constant,
                per_attempt_iterations,
                func,
                progress_bar,
            )
            attempts.append(attempt)
            attempts_in_round += 1
            progress_bar.set_postfix(
                budget=per_attempt_iterations,
                total_iterations=sum(item.iterations for item in attempts),
                divisor=attempt.divisor,
            )

            if 1 < attempt.divisor < number:
                return PollardRhoResult(
                    number, attempt.divisor, attempts,
                    perf_counter() - total_started, "success", mapping,
                )
            if attempt.interrupted:
                return PollardRhoResult(
                    number, None, attempts,
                    perf_counter() - total_started, "interrupted", mapping,
                )

            failed_starts += 1
            current_start = rng.randrange(2, number - 1)
            if failed_starts == 5 and func is None:
                current_constant = rng.randrange(1, number - 1)
                failed_starts = 0

            # max_attempts is a tuning interval, not a terminal failure count.
            if attempts_in_round >= max_attempts:
                attempts_in_round = 0
                per_attempt_iterations *= 2
                progress_bar.add_budget(per_attempt_iterations * max_attempts)
                if func is None:
                    current_constant = rng.randrange(1, number - 1)
    except KeyboardInterrupt:
        return PollardRhoResult(
            number, None, attempts, perf_counter() - total_started, "interrupted", mapping
        )
    finally:
        progress_bar.close()



class PollardRho(FactorizationAlgorithm[PollardRhoResult]):
    """Pollard rho factoriser configured with a mapping and restart policy."""

    def __init__(
        self,
        func: Callable[[int, int], int] | None = None,
        *,
        start: int = 2,
        constant: int = 1,
        max_iterations: int = 2_000_000,
        max_attempts: int = 100,
        seed: int = 53,
        progress: bool | None = None,
    ) -> None:
        self.func = func
        self.start = start
        self.constant = constant
        self.max_iterations = max_iterations
        self.max_attempts = max_attempts
        self.seed = seed
        self.progress = progress

    def factor(self, number: int) -> PollardRhoResult:
        return _run_pollard_rho(
            number,
            self.func,
            start=self.start,
            constant=self.constant,
            max_iterations=self.max_iterations,
            max_attempts=self.max_attempts,
            seed=self.seed,
            progress=self.progress,
        )

    def print_report(self, result: PollardRhoResult) -> None:
        print_pollard_rho_report(result)


def pollard_rho(
    number: int,
    func: Callable[[int, int], int] | None = None,
    *,
    start: int = 2,
    constant: int = 1,
    max_iterations: int = 2_000_000,
    max_attempts: int = 100,
    seed: int = 53,
    progress: bool | None = None,
) -> PollardRhoResult:
    """Compatibility wrapper for :class:`PollardRho`."""
    return PollardRho(
        func,
        start=start,
        constant=constant,
        max_iterations=max_iterations,
        max_attempts=max_attempts,
        seed=seed,
        progress=progress,
    ).factor(number)


def pollard_rho_factor(
    number: int,
    func: Callable[[int, int], int] | None = None,
    *,
    start: int = 2,
    constant: int = 1,
    max_iterations: int = 2_000_000,
    max_attempts: int = 100,
    seed: int = 53,
    progress: bool | None = None,
) -> int:
    """Return one non-trivial factor, or raise RuntimeError if none was found."""
    result = pollard_rho(
        number,
        func,
        start=start,
        constant=constant,
        max_iterations=max_iterations,
        max_attempts=max_attempts,
        seed=seed,
        progress=progress,
    )
    if result.factor is None:
        raise RuntimeError(f"Pollard rho did not find a factor (status: {result.status})")
    return result.factor


def print_pollard_rho_report(result: PollardRhoResult) -> None:
    """Print the parameters, trace excerpts, timings and conclusion."""
    n = result.number
    print("=" * 78)
    print("POLLARD RHO METHOD")
    print(f"n = {n}")
    print(f"Mapping: {result.mapping}")
    print("Iteration: a <- f(a), b <- f(f(b)), d <- gcd(|a - b|, n)")

    for index, attempt in enumerate(result.attempts, start=1):
        parameters = f"x0 = {attempt.start}"
        if result.mapping.startswith("f(x)"):
            parameters += f", k = {attempt.constant}"
        print(f"\nATTEMPT {index}: {parameters}")
        print(f"Iterations: {attempt.iterations}")
        print(" iter | a | b | gcd(|a-b|, n)")
        print("------+" + "-" * 69)

        rows = attempt.first_steps
        if attempt.iterations > 10:
            rows = rows + attempt.last_steps
        elif attempt.iterations > 5:
            # The first list contains the first five rows; append the remaining rows.
            rows = rows + [row for row in attempt.last_steps if row[0] > 5]

        for index_in_rows, (iteration, a, b, divisor) in enumerate(rows):
            if attempt.iterations > 10 and index_in_rows == 5:
                print("  ... | ... | ... | ...")
            print(f"{iteration:>5} | {a} | {b} | {divisor}")

        if 1 < attempt.divisor < n:
            print(f"Result: non-trivial divisor d = {attempt.divisor} found.")
        elif attempt.divisor == n:
            print("Result: d = n; this attempt failed and was restarted.")
        elif attempt.interrupted:
            print("Result: interrupted by the user.")
        else:
            print("Result: iteration limit reached with d = 1; another start was tried.")
        print(f"Attempt time: {attempt.elapsed:.6f} s")

    print("\nSUMMARY")
    print(f"Status: {result.status}")
    print(f"Total iterations: {result.total_iterations}")
    print(f"Execution time: {result.elapsed:.6f} s")

    if result.factor is not None:
        p, q = result.factor, n // result.factor
        print(f"Factorization: {n} = {p} * {q}")
        print(f"Verification: {p} * {q} = {p * q}")
        print("Conclusion: 1 < gcd(|a-b|, n) < n, so a non-trivial divisor was found.")
    elif result.status == "prime":
        print("No non-trivial factor: n is one of the primes 2 or 3.")
    else:
        print("No non-trivial divisor was found; this does not prove that n is prime.")
        expected = integer_ceil_sqrt(integer_ceil_sqrt(n))
        print("Heuristic estimate for a balanced semiprime: O(n^(1/4)) iterations.")
        print(f"Approximate expected work: {expected} iterations.")
        if result.total_iterations and result.elapsed > 0:
            speed = result.total_iterations / result.elapsed
            remaining = max(0, expected - result.total_iterations)
            print(f"Measured speed: {speed:.2f} iterations/s.")
            print(f"Estimated remaining time: {remaining / speed:.3f} s (heuristic).")
    print("=" * 78)
