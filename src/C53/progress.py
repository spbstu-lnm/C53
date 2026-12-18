"""Stable terminal status and periodic detailed progress reporting."""

import sys
from math import isfinite, log10
from time import perf_counter

from tqdm import tqdm


def estimate_log10_seconds(
    remaining_operations: int,
    measured_operation_seconds: float,
    measured_operations: int,
    *,
    complexity_scale_log10: float = 0.0,
) -> float | None:
    """Estimate remaining seconds in log10 space from measured operation cost.

    ``complexity_scale_log10`` scales the measured operation to the
    worst-case operation size without overflowing for very large integers.
    """
    if (
        remaining_operations <= 0
        or measured_operations <= 0
        or measured_operation_seconds <= 0
        or not isfinite(measured_operation_seconds)
        or not isfinite(complexity_scale_log10)
    ):
        return None
    average_seconds = measured_operation_seconds / measured_operations
    if average_seconds <= 0 or not isfinite(average_seconds):
        return None
    return (
        log10(remaining_operations)
        + log10(average_seconds)
        + complexity_scale_log10
    )


def format_log10_seconds(log10_seconds: float | None) -> str:
    """Format a base-10 logarithmic duration without overflowing."""
    if log10_seconds is None or not isfinite(log10_seconds):
        return "n/a"
    if log10_seconds < 6:
        return f"{10 ** log10_seconds:.3g}s"
    return f"10^{log10_seconds:.3g}s"


class SearchProgress:
    """Track one complete adaptive search without resetting global counters.

    The tqdm line contains only fixed-width, high-level fields. Volatile
    algorithm metrics are written to stdout periodically, away from the bar.
    """

    _DETAIL_INTERVAL = 5.0
    _MIN_ETA_SAMPLE_SECONDS = 0.5
    _ATTEMPT_WIDTH = 8

    def __init__(
        self,
        *,
        total: int,
        desc: str,
        unit: str,
        enabled: bool | None,
        detail_interval: float = _DETAIL_INTERVAL,
    ) -> None:
        if detail_interval < 0:
            raise ValueError("detail_interval must not be negative")

        self._started_at = perf_counter()
        self._last_detail_at = self._started_at - detail_interval
        self._detail_interval = detail_interval
        self._metrics: dict[str, object] = {}
        self._stage = "initialising"
        self._attempt = 0
        self._work_done = 0
        self._eta_work_remaining: float | None = None
        self._complexity_eta_log10_seconds: float | None = None

        if enabled is None:
            self._display_enabled = (
                sys.stdout.isatty() and sys.stderr.isatty()
            )
            disable_bar = None
        else:
            self._display_enabled = enabled
            disable_bar = not enabled

        self._bar = tqdm(
            total=total,
            desc=desc,
            unit=unit,
            ncols=120,
            dynamic_ncols=False,
            leave=True,
            mininterval=0.2,
            smoothing=0.1,
            disable=disable_bar,
            bar_format=(
                "{desc:<16.16} {bar:28} {percentage:6.2f}% "
                "| {postfix}"
            ),
        )
        self._refresh_status()

    @property
    def n(self) -> int:
        """Return the number of completed work units across the whole search."""
        return self._work_done

    @property
    def total(self) -> int | None:
        """Return the cumulative scheduled work budget."""
        return self._bar.total

    @property
    def eta_seconds(self) -> float | None:
        """Return the current heuristic ETA, or None until it is measurable."""
        return self._eta_seconds()

    def update(self, amount: int = 1) -> None:
        """Record completed work and emit detailed metrics at a fixed interval."""
        self._work_done += amount
        self._refresh_status()
        self._bar.update(amount)
        self._emit_details()

    def add_budget(self, amount: int) -> None:
        """Extend the cumulative budget when another adaptive stage is scheduled."""
        if amount < 0:
            raise ValueError("additional progress budget must not be negative")
        if amount == 0:
            return
        if self._bar.total is None:
            self._bar.total = self._work_done + amount
        else:
            self._bar.total += amount
        self._bar.refresh()
        self._emit_details()

    def set_description(self, description: str) -> None:
        """Update the detailed stage label without changing the status-line width."""
        self._stage = description
        self._emit_details()

    def set_attempt(self, attempt: int) -> None:
        """Set the global attempt/pass counter shown in the status line."""
        if attempt < 0:
            raise ValueError("attempt must not be negative")
        self._attempt = attempt
        self._refresh_status()

    def set_eta_work_remaining(self, work_units: float | None) -> None:
        """Set a heuristic estimate of work remaining until a factor is found."""
        if work_units is not None and work_units < 0:
            raise ValueError("estimated remaining work must not be negative")
        self._eta_work_remaining = work_units
        self._refresh_status()

    @property
    def complexity_eta_log10_seconds(self) -> float | None:
        """Return the separate worst-case complexity ETA in log10 seconds."""
        return self._complexity_eta_log10_seconds

    def set_complexity_eta_log10_seconds(self, value: float | None) -> None:
        """Set the worst-case ETA independently of the heuristic ETA.

        The heuristic ETA remains the value used by ``stop_on_eta``.
        """
        if value is not None and not isfinite(value):
            raise ValueError("complexity ETA must be finite or None")
        self._complexity_eta_log10_seconds = value
        self._refresh_status()

    def set_postfix(self, **metrics: object) -> None:
        """Store volatile method metrics for the periodic stdout report."""
        self._metrics = metrics
        self._emit_details()

    def _format_clock(self, seconds: float) -> str:
        """Format a duration into a fixed-width HH:MM:SS field."""
        seconds = max(0, int(seconds))
        if seconds >= 360_000:
            return ">99:59:59"
        hours, remainder = divmod(seconds, 3_600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _eta_seconds(self) -> float | None:
        elapsed = perf_counter() - self._started_at
        if (
            self._eta_work_remaining is None
            or self._work_done == 0
            or elapsed < self._MIN_ETA_SAMPLE_SECONDS
        ):
            return None
        work_rate = self._work_done / elapsed
        if work_rate <= 0:
            return None
        return self._eta_work_remaining / work_rate

    def _status_text(self) -> str:
        elapsed = self._format_clock(perf_counter() - self._started_at)
        eta_seconds = self._eta_seconds()
        eta = self._format_clock(eta_seconds) if eta_seconds is not None else "n/a"
        worst_case_eta = format_log10_seconds(self._complexity_eta_log10_seconds)
        if len(worst_case_eta) > 10:
            worst_case_eta = worst_case_eta[:9] + "+"
        attempt = min(self._attempt, 99_999_999)
        return (
            f"try {attempt:0{self._ATTEMPT_WIDTH}d} "
            f"| T+{elapsed:>9} | ETA~{eta:>9} | WC~{worst_case_eta:>10}"
        )

    def _refresh_status(self) -> None:
        self._bar.set_postfix_str(self._status_text(), refresh=False)

    def _emit_details(self, *, force: bool = False) -> None:
        if not self._display_enabled:
            return
        now = perf_counter()
        if not force and now - self._last_detail_at < self._detail_interval:
            return

        elapsed = now - self._started_at
        eta_seconds = self._eta_seconds()
        details = {
            "stage": self._stage,
            "attempt": self._attempt,
            "work_total": self._work_done,
            "budget": self._bar.total,
            "elapsed_total": f"{elapsed:.1f}s",
            "eta_factor": (
                f"{eta_seconds:.1f}s (heuristic)"
                if eta_seconds is not None else "n/a"
            ),
            "worst_case_eta": format_log10_seconds(
                self._complexity_eta_log10_seconds
            ),
            **self._metrics,
        }
        summary = " | ".join(f"{key}={value}" for key, value in details.items())
        print(f"\n[progress] {summary}", file=sys.stdout, flush=True)
        self._last_detail_at = now

    def close(self) -> None:
        """Close the terminal display."""
        self._bar.close()


def create_progress_bar(
    *,
    total: int,
    desc: str,
    unit: str,
    enabled: bool | None,
    detail_interval: float = SearchProgress._DETAIL_INTERVAL,
) -> SearchProgress:
    """Create one cumulative progress reporter for a factorisation call."""
    return SearchProgress(
        total=total,
        desc=desc,
        unit=unit,
        enabled=enabled,
        detail_interval=detail_interval,
    )
