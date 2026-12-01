"""Common interface for factorisation algorithms and their reports."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar


ResultT = TypeVar("ResultT")


def format_sequence(values: tuple[object, ...] | list[object], limit: int = 10) -> str:
    """Format a report sequence, abbreviating long traces predictably."""

    if len(values) <= limit:
        return str(tuple(values))

    return f"{tuple(values[:5])} ... {tuple(values[-5:])} (total: {len(values)})"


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
