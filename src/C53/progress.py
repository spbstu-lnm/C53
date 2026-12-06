"""Shared progress reporting for one complete factorisation search."""

from time import perf_counter

from tqdm import tqdm


class SearchProgress:
    """One cumulative progress bar spanning all retries and parameter changes.

    The finite total is the work scheduled up to the next parameter-retuning
    checkpoint. New checkpoints extend the same bar instead of resetting it.
    Consequently, elapsed time and completed work are cumulative for the whole
    factorisation call, while tqdm's ETA estimates the current scheduled window.
    """

    _POSTFIX_INTERVAL = 0.2

    def __init__(
        self,
        *,
        total: int,
        desc: str,
        unit: str,
        enabled: bool | None,
    ) -> None:
        self._started_at = perf_counter()
        self._last_postfix_update = self._started_at
        self._metrics: dict[str, object] = {}
        self._work_done = 0
        disable = None if enabled is None else not enabled
        self._bar = tqdm(
            total=total,
            desc=desc,
            unit=unit,
            dynamic_ncols=True,
            leave=True,
            mininterval=self._POSTFIX_INTERVAL,
            smoothing=0.1,
            disable=disable,
            bar_format=(
                "{l_bar}{bar}| {n_fmt}/{total_fmt} "
                "[{elapsed} < ETA(next retune): {remaining}, {rate_fmt}{postfix}]"
            ),
        )
        self._refresh_postfix(self._started_at)

    @property
    def n(self) -> int:
        """Return the number of work units completed across all stages."""
        return self._work_done

    @property
    def total(self) -> int | None:
        """Return the currently scheduled cumulative work budget."""
        return self._bar.total

    def update(self, amount: int = 1) -> None:
        """Record completed work without resetting earlier stages."""
        self._work_done += amount
        self._bar.update(amount)
        now = perf_counter()
        if now - self._last_postfix_update >= self._POSTFIX_INTERVAL:
            self._refresh_postfix(now)
            self._last_postfix_update = now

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

    def set_description(self, description: str) -> None:
        """Update the visible stage label while preserving global progress."""
        self._bar.set_description(description)

    def set_postfix(self, **metrics: object) -> None:
        """Replace stage-specific metrics and retain global timing counters."""
        self._metrics = metrics
        self._refresh_postfix()

    def _refresh_postfix(self, now: float | None = None) -> None:
        current = perf_counter() if now is None else now
        elapsed = current - self._started_at
        postfix = {
            "work_total": f"{self._work_done:,}",
            "elapsed_total": f"{elapsed:.1f}s",
            **self._metrics,
        }
        self._bar.set_postfix(postfix, refresh=False)

    def close(self) -> None:
        """Close the terminal display."""
        self._bar.close()


def create_progress_bar(
    *,
    total: int,
    desc: str,
    unit: str,
    enabled: bool | None,
) -> SearchProgress:
    """Create cumulative progress; None delegates TTY detection to tqdm."""
    return SearchProgress(total=total, desc=desc, unit=unit, enabled=enabled)
