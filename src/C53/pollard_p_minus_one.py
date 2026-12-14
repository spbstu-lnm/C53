"""Pollard's p-1 integer factorisation method with adaptive stage-one bounds."""

from dataclasses import dataclass
from math import ceil, isfinite, log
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


@dataclass(frozen=True)
class PollardPMinusOneTimeEstimate:
    """Heuristic factor-time estimate for the current stage-one bound."""

    smoothness_parameter: float
    smoothness_probability: float
    separating_probability: float
    expected_attempts: float | None
    seconds_per_attempt: float | None
    estimated_seconds: float | None
    calibration_attempts: int
    calibration_source: str


def _dickman_rho(parameter: float) -> float:
    """Numerically approximate the Dickman-de Bruijn rho function."""
    if parameter <= 1.0:
        return 1.0

    step = 0.01
    steps_per_unit = round(1.0 / step)
    target_steps = ceil(parameter / step)
    values = [1.0] * (steps_per_unit + 1)

    def delayed_value(argument: float) -> float:
        if argument <= 1.0:
            return 1.0
        position = argument / step
        left = int(position)
        fraction = position - left
        if left + 1 >= len(values):
            return values[-1]
        return values[left] * (1.0 - fraction) + values[left + 1] * fraction

    def derivative(argument: float) -> float:
        return -delayed_value(argument - 1.0) / argument

    for index in range(steps_per_unit, target_steps):
        argument = index * step
        value = values[index]
        k1 = derivative(argument)
        k2 = derivative(argument + step / 2.0)
        k3 = derivative(argument + step / 2.0)
        k4 = derivative(argument + step)
        next_value = value + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        values.append(max(0.0, next_value))
        if values[-1] < 1e-300:
            return 0.0

    position = parameter / step
    left = int(position)
    fraction = position - left
    if left + 1 >= len(values):
        return values[-1]
    return values[left] * (1.0 - fraction) + values[left + 1] * fraction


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
                    estimate = self._estimate_factor_time(number, current_bound, attempts)
                    self._set_progress_eta(progress_bar, estimate, started)
                    progress_bar.set_postfix(
                        B=current_bound,
                        bases=len(attempts),
                        batch_progress=f"{stage_attempts}/{attempts_per_bound}",
                        full_gcds=full_gcd_failures,
                        p_separating=(
                            f"{estimate.separating_probability:.3e}"
                            if estimate.separating_probability > 0 else "n/a"
                        ),
                        expected_bases=(
                            f"{estimate.expected_attempts:.2e}"
                            if estimate.expected_attempts is not None else "n/a"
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
            print("\nPARAMETER HISTORY")
            for index, (bound, count, last) in enumerate(result.base_history, start=1):
                primes = primes_up_to(bound)
                exponents = tuple(
                    (prime, self._prime_power_exponent(bound, prime))
                    for prime in primes
                )
                label = "initial" if index == 1 else f"updated stage {index}"
                print(f"\n{label}: B={bound}")
                print(f"Factor base ({count} primes, last={last}): "
                      f"{format_sequence(primes, limit=len(primes))}")
                print(f"l_i (prime:exponent) for B={bound}: "
                      f"{format_sequence(exponents, limit=len(exponents))}")
        elif result.status == "interrupted":
            print("The initial prime base was not fully constructed before interruption.")
        else:
            print("Stage one was not run because an input shortcut or primality precheck applied.")

        print("\nStage-one exponent: M(B) = product(p_i ** l_i), "
              "where l_i = floor(log_p_i(B)).")
        print("Base-selection changes: gcd = 1 -> increase B; repeated gcd = n -> "
              "decrease B to seek a separating smoothness bound.")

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
            print("Conclusion: a non-trivial gcd was found.")
        elif result.status == "interrupted":
            print("Conclusion: interrupted by the user; the complete parameter history and all "
                  "completed and partially completed base runs are shown above.")
        else:
            print("No non-trivial divisor was found; this does not prove primality.")

        self._print_remaining_estimate(result)
        print("=" * 78)

    @staticmethod
    def _estimate_factor_time(
        number: int,
        bound: int,
        attempts: tuple[PollardPMinusOneAttempt, ...] | list[PollardPMinusOneAttempt],
    ) -> PollardPMinusOneTimeEstimate:
        """Estimate factor time for a balanced semiprime at a fixed bound.

        The separating probability approximates the event that exactly one of
        p-1 and q-1 is B-smooth. It is optimistic because it ignores random bases
        whose powers are also 1 modulo the non-smooth side. The expected base
        count is geometric; actual performance can differ substantially for
        unbalanced or atypical inputs.
        """
        bit_length = number.bit_length()
        smoothness_parameter = (0.5 * log(number)) / log(bound)
        smoothness_probability = _dickman_rho(smoothness_parameter)
        separating_probability = 2.0 * smoothness_probability * (
            1.0 - smoothness_probability
        )
        expected_attempts = (
            1.0 / separating_probability if separating_probability > 0 else None
        )

        completed = [
            attempt
            for attempt in attempts
            if attempt.completed
            and attempt.divisor is not None
            and attempt.elapsed > 0
            and attempt.bound >= 2
            and not (
                attempt.initial_divisor is not None
                and 1 < attempt.initial_divisor < number
            )
        ]
        current_bound_samples = [
            attempt for attempt in completed if attempt.bound == bound
        ]
        samples = current_bound_samples or completed
        if current_bound_samples:
            calibration_source = f"{len(samples)} completed attempt(s) at current B"
        elif samples:
            calibration_source = (
                f"{len(samples)} completed attempt(s), scaled linearly by B"
            )
        else:
            calibration_source = "no completed stage-one attempt"

        seconds_per_attempt = None
        estimated_seconds = None
        if samples:
            # One stage-one exponentiation needs O(log M(B)) = O(B) modular
            # multiplications. With k-bit operands and classical multiplication,
            # this is O(B * k^2) bit operations. Calibrate that proxy using runs.
            complexity_units = bound * bit_length * bit_length
            measured_coefficients = [
                attempt.elapsed / (
                    attempt.bound * bit_length * bit_length
                )
                for attempt in samples
            ]
            seconds_per_unit = sum(measured_coefficients) / len(measured_coefficients)
            seconds_per_attempt = seconds_per_unit * complexity_units
            if expected_attempts is not None:
                candidate = expected_attempts * seconds_per_attempt
                if isfinite(candidate):
                    estimated_seconds = candidate

        return PollardPMinusOneTimeEstimate(
            smoothness_parameter=smoothness_parameter,
            smoothness_probability=smoothness_probability,
            separating_probability=separating_probability,
            expected_attempts=expected_attempts,
            seconds_per_attempt=seconds_per_attempt,
            estimated_seconds=estimated_seconds,
            calibration_attempts=len(samples),
            calibration_source=calibration_source,
        )

    @staticmethod
    def _set_progress_eta(
        progress_bar,
        estimate: PollardPMinusOneTimeEstimate,
        started: float,
    ) -> None:
        """Translate the wall-clock estimate into the progress bar's work units."""
        elapsed = perf_counter() - started
        if (
            estimate.estimated_seconds is None
            or progress_bar.n <= 0
            or elapsed <= 0
        ):
            progress_bar.set_eta_work_remaining(None)
            return
        work_remaining = estimate.estimated_seconds * progress_bar.n / elapsed
        if not isfinite(work_remaining):
            progress_bar.set_eta_work_remaining(None)
            return
        progress_bar.set_eta_work_remaining(work_remaining)

    def _print_remaining_estimate(self, result: PollardPMinusOneResult) -> None:
        if result.factor is not None:
            print("Remaining-time estimate: not applicable; a factor was found.")
            return
        if result.status == "prime":
            print("Remaining-time estimate: not applicable; primality precheck stopped stage one.")
            return

        estimate = self._estimate_factor_time(
            result.number, result.bound, result.attempts
        )
        bit_length = result.number.bit_length()
        complexity_units = result.bound * bit_length * bit_length

        print("ETA MODEL (heuristic, current B)")
        print(f"n bit length k: {bit_length}")
        print(
            f"Stage-one exponent M(B)=lcm(1,...,B); log2(M(B)) is approximately "
            f"B/ln(2) = {result.bound / log(2):.3e}."
        )
        print(
            f"Per base: O(B) modular multiplications; with classical k-bit "
            f"multiplication the bit complexity is O(B*k^2). "
            f"Current complexity proxy B*k^2 = {complexity_units:.3e}."
        )
        print(
            "Smoothness model: assume n=p*q with p and q near sqrt(n), "
            "and treat p-1 and q-1 as independent random integers."
        )
        print(
            f"u = ln(sqrt(n))/ln(B) = {estimate.smoothness_parameter:.4f}; "
            f"Dickman rho(u) = {estimate.smoothness_probability:.6e}."
        )
        print(
            "Approximate probability that exactly one of p-1 and q-1 is "
            f"B-smooth: {estimate.separating_probability:.6e}."
        )
        if estimate.expected_attempts is None:
            print(
                "Expected number of bases at this B: unavailable; the model "
                "predicts a negligible separating probability. The adaptive "
                "bound changes are expected to move the search to another B."
            )
        else:
            print(
                f"Expected additional base attempts at fixed B: "
                f"{estimate.expected_attempts:.3e}."
            )

        if estimate.seconds_per_attempt is None:
            print(
                "Wall-clock ETA: unavailable until at least one complete "
                "stage-one base attempt provides a timing calibration."
            )
        else:
            print(
                f"Estimated time per base at B={result.bound}: "
                f"{estimate.seconds_per_attempt:.6e} s "
                f"(calibration: {estimate.calibration_source})."
            )
            if estimate.estimated_seconds is None:
                print(
                    "Estimated time to find a factor at fixed B: too large for "
                    "a stable floating-point estimate."
                )
            else:
                print(
                    f"Estimated time to find a factor at fixed B: "
                    f"{estimate.estimated_seconds:.6e} s."
                )
            if result.attempts_per_bound:
                batch_seconds = estimate.seconds_per_attempt * result.attempts_per_bound
                print(
                    f"Estimated time for one configured batch "
                    f"({result.attempts_per_bound} bases at this B): "
                    f"{batch_seconds:.6e} s."
                )

        print(
            "Limitations: this is not a guaranteed completion time. It assumes "
            "a balanced semiprime and independent random factor smoothness. "
            "It is optimistic because it ignores bases whose powers are also "
            "1 modulo the non-smooth factor, and it models the random-base phase "
            "rather than the initial configured bases. The actual algorithm "
            "changes B adaptively, so the estimate is recomputed after each "
            "attempt and each bound change."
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
