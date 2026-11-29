"""implements number factorization algorithms"""


from typing_extensions import Self
from collections.abc import Callable

from .gcd import ExtendedEuclidAlgorithm


class PollardRho:
    def __new__(cls) -> Self:
        raise TypeError(f"{cls.__name__} is a namespace")
    
    @staticmethod
    def _default_poly(x: int, n: int, k: int = 1) -> int:
        return (x * x + k) % n

    @staticmethod
    def _perform_round(n: int, c: int, f: Callable[[int], int]) -> int | None:
        a = b = c

        d = 1
        while d == 1:
            a = f(a) % n
            b = f(f(b) % n) % n

            d = ExtendedEuclidAlgorithm.get_gcd(a - b, n)

        if d == n:
            return None

        return d

    
def pollard_rho_factor(
        number: int,
        func: Callable[[int, int], int],
        
) -> int:
    return 0
