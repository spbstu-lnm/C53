#!/usr/bin/env python3
"""module entry point"""

from argparse import ArgumentParser, Namespace
from sys import exit, stderr

from .continued_fraction import ContinuedFractionFactorization
from .pollard_p_minus_one import PollardPMinusOne
from .pollard_rho import PollardRho
from .quadratic_sieve import QuadraticSieve

from .primality import MillerRabinTest


def parse_args() -> Namespace:
    parser = ArgumentParser(
        prog='C53',
        description='CLI tool for number factorization',
    )

    parser.add_argument("number", type=int, help="integer to factor")
    parser.add_argument(
        "method", choices=("rho", "p-1", "qs", "cfrac"),
        help="factorisation algorithm",
    )

    parser.add_argument(
        "--bound", type=int, default=1_000, 
        help="initial upper limit of the prime factor base",
    )
    parser.add_argument(
        "--limit", type=int, default=50_000,
        help="initial iteration budget or sieve interval size",
    )
    parser.add_argument(
        "--attempts", type=int, default=100,
        help="retries between automatic parameter increases",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable the live progress display",
    )
    parser.add_argument(
        "--stop-on-eta",
        action="store_true",
        help="stop QS or CFRAC once a measurable ETA is available and print the partial report",
    )

    args = parser.parse_args()
    if args.stop_on_eta and args.method not in ("qs", "cfrac"):
        parser.error("--stop-on-eta is supported only for qs and cfrac")

    return args


def main() -> None:
    try:
        args = parse_args()

        if MillerRabinTest(25).is_prime(args.number).is_prime:
            raise ValueError("entered number is prime")
        if args.number < 2:
            raise ValueError("number must not be less than 2")

        progress = False if args.no_progress else None

        if args.method == "p-1":
            algorithm = PollardPMinusOne(
                args.bound, max_attempts=args.attempts, progress=progress,
            )
        elif args.method == "qs":
            algorithm = QuadraticSieve(
                args.bound, args.limit, args.attempts, progress=progress,
                stop_on_eta=args.stop_on_eta,
            )
        elif args.method == "cfrac":
            algorithm = ContinuedFractionFactorization(
                args.bound, args.limit, args.attempts, progress=progress,
                stop_on_eta=args.stop_on_eta,
            )
        else:
            algorithm = PollardRho(
                max_iterations=args.limit, max_attempts=args.attempts,
                progress=progress,
            )

        result = algorithm.execute(args.number)
        if result.status == "interrupted":
            exit(130)

    except KeyboardInterrupt:
        print("\nCaught keyboard interrupt. Exiting...", file=stderr)
        exit(130)
    except Exception as e:
        print(f"\nUnhandled exception: {e}", file=stderr)
        exit(1)


if __name__ == '__main__':
    main()
