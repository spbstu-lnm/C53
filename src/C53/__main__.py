#!/usr/bin/env python3
"""module entry point"""

from argparse import ArgumentParser, Namespace
from sys import exit, stderr

from .primality import MillerRabinTest  # TODO: check if required


MILLER_RABIN_ROUND_AMT = 5


def parse_args() -> Namespace:
    parser = ArgumentParser(
        prog='C53',
        description='CLI tool for number factorization',
    )

    parser.add_argument('number', type=int)

    # TODO

    args = parser.parse_args()

    return args


def main() -> None:
    try:
        args = parse_args()

        # TODO
    
    except KeyboardInterrupt:
        print("\nCaught keyboard interrupt. Exiting...", file=stderr)
        exit(130)
    except Exception as e:
        print(f"\nUnhandled exception: {e}", file=stderr)
        exit(1)


if __name__ == '__main__':
    main()
