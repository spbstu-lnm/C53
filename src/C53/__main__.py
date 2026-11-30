#!/usr/bin/env python3
"""module entry point"""

from argparse import ArgumentParser, Namespace
from sys import exit, stderr

from .continued_fraction import ContinuedFractionFactorization
from .pollard_p_minus_one import PollardPMinusOne
from .pollard_rho import pollard_rho, print_pollard_rho_report
from .quadratic_sieve import QuadraticSieve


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
    parser.add_argument("--bound", type=int, default=1_000, help="upper limit of the prime factor base")
    parser.add_argument("--limit", type=int, default=50_000, help="iteration or interval limit")

    args = parser.parse_args()

    return args


def main() -> None:
    try:
        args = parse_args()

        if args.method == "rho":
            print_pollard_rho_report(pollard_rho(args.number, max_iterations=args.limit))
            return

        if args.method == "p-1":
            result = PollardPMinusOne(args.bound).factor(args.number)
        elif args.method == "qs":
            result = QuadraticSieve(args.bound, args.limit).factor(args.number)
        else:
            result = ContinuedFractionFactorization(args.bound, args.limit).factor(args.number)

        print(f"Method: {args.method}")
        print(f"n = {result.number}")
        print(f"Status: {result.status}")
        print(f"Factor base: {getattr(result, 'factor_base', ())}")
        print(f"Execution time: {result.elapsed:.6f} s")
        if result.factor is not None:
            print(f"Factorization: {result.number} = {result.factor} * {result.number // result.factor}")
        else:
            print("No non-trivial divisor was found with these parameters.")
    
    except KeyboardInterrupt:
        print("\nCaught keyboard interrupt. Exiting...", file=stderr)
        exit(130)
    except Exception as e:
        print(f"\nUnhandled exception: {e}", file=stderr)
        exit(1)


if __name__ == '__main__':
    main()
