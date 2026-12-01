"""Common interface for factorisation algorithms and their reports."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


ResultT = TypeVar("ResultT")


def format_integer(value: int, max_digits: int = 80) -> str:
    """Render huge integers compactly without hitting Python's digit limit."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value == 0:
        return "0"

    # Convert in small base-10 chunks, each safely below Python's conversion cap.
    chunks: list[int] = []
    rest = value
    while rest:
        rest, chunk = divmod(rest, 1_000_000_000)
        chunks.append(chunk)
    digits = str(chunks[-1]) + "".join(f"{part:09d}" for part in reversed(chunks[:-1]))
    if len(digits) <= max_digits:
        return sign + digits
    head = max_digits // 2
    tail = max_digits - head
    return f"{sign}{digits[:head]}…{digits[-tail:]} ({len(digits)} digits)"


def format_value(value: object) -> str:
    """Format report values while abbreviating oversized integers recursively."""
    if isinstance(value, int):
        return format_integer(value)
    if isinstance(value, tuple):
        return "(" + ", ".join(format_value(item) for item in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, list):
        return "[" + ", ".join(format_value(item) for item in value) + "]"
    return str(value)


def format_sequence(values: tuple[object, ...] | list[object], limit: int = 10) -> str:
    """Format a report sequence, abbreviating long traces predictably."""

    if len(values) <= limit:
        return format_value(tuple(values))

    return f"{format_value(tuple(values[:5]))} ... {format_value(tuple(values[-5:]))} (total: {len(values)})"


class FactorizationAlgorithm(ABC, Generic[ResultT]):
    """Factor an integer and present all data needed for a lab report."""

    @abstractmethod
    def factor(self, number: int) -> ResultT:
        """Run the algorithm and return its complete trace."""

    @abstractmethod
    def print_report(self, result: ResultT) -> None:
        """Print the trace in a form suitable for the laboratory report."""

    def execute(self, number: int) -> ResultT:
        """Factor ``number``, print the report and return the result."""

        result = self.factor(number)
        self.print_report(result)

        return result
