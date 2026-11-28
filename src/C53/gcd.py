"""implements algorithms for finding Greatest Common Divisor (GCD)."""


from dataclasses import dataclass


class ExtendedEuclidAlgorithm:
    def perform_and_get_report(self, a, b) -> ExtendedGCDReport:
        report = ExtendedGCDReport(a, b)
        
        # TODO

        return report

    def perform_and_get_result(self, a, b) -> int:
        return self.perform_and_get_report(a, b).gcd


@dataclass
class ExtendedGCDReport:
    a: int
    b: int
    gcd: int = 1
    x: int = -1
    y: int = -1
