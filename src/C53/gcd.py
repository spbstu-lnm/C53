"""implements algorithms for finding Greatest Common Divisor (GCD)."""

from __future__ import annotations


from dataclasses import dataclass


class ExtendedEuclidAlgorithm:
    @staticmethod
    def get_report(a: int, b: int) -> ExtendedGCDReport:
        if a < 0 or b < 0:
            raise ValueError("a and b must be non-negative")

        original_a, original_b = a, b
        prev_r, curr_r = a, b
        prev_x, curr_x = 1, 0
        prev_y, curr_y = 0, 1

        i = 0
        while curr_r != 0:
            q, next_r = divmod(prev_r, curr_r)

            prev_r, curr_r = curr_r, next_r
            prev_x, curr_x = curr_x, prev_x - q * curr_x
            prev_y, curr_y = curr_y, prev_y - q * curr_y
            
            i += 1

        return ExtendedGCDReport(
            a=original_a, b=original_b,
            gcd=prev_r,
            x=prev_x, y=prev_y,
            iteration_cnt=i,
        )

    @classmethod
    def get_gcd(cls, a: int, b: int) -> int:
        return cls.get_report(a, b).gcd


@dataclass(frozen=True)
class ExtendedGCDReport:
    a: int
    b: int
    gcd: int
    x: int
    y: int
    iteration_cnt: int = 0

    def __str__(self) -> str:
        return (
            "Extended GCD Report\n"
            f"    A: {self.a} // B: {self.b}\n"
            f"    GCD: {self.gcd}\n"
            f"    X: {self.x} // Y: {self.y}"
        )
