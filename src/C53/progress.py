"""Shared terminal progress-bar helpers."""

from tqdm import tqdm


def create_progress_bar(
    *,
    total: int,
    desc: str,
    unit: str,
    enabled: bool | None,
):
    """Create a tqdm bar; None lets tqdm detect whether stderr is interactive."""
    disable = None if enabled is None else not enabled
    return tqdm(
        total=total,
        desc=desc,
        unit=unit,
        dynamic_ncols=True,
        leave=True,
        mininterval=0.2,
        smoothing=0.1,
        disable=disable,
    )
