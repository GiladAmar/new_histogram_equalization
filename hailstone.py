"""
Hailstone Conjecture (Collatz Conjecture) Explorer
===================================================
The Collatz conjecture states that for any positive integer n, repeatedly
applying the following rules will eventually reach 1:

    if n is even: n = n / 2
    if n is odd:  n = 3n + 1

This module provides tools to compute hailstone sequences, verify the
conjecture over ranges of integers, and gather statistics.

Note: The conjecture remains unproven in general as of 2026, but has been
verified computationally for all integers up to at least 2^68.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import Generator


def hailstone_sequence(n: int) -> list[int]:
    """Return the full hailstone sequence starting from n, ending at 1.

    Args:
        n: Starting positive integer.

    Returns:
        List of integers in the sequence, including n and 1.

    Raises:
        ValueError: If n is not a positive integer.
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")

    seq = [n]
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        seq.append(n)
    return seq


def hailstone_stream(n: int) -> Generator[int, None, None]:
    """Yield successive terms of the hailstone sequence starting from n.

    More memory-efficient than hailstone_sequence when only iteration is needed.
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")

    yield n
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        yield n


@lru_cache(maxsize=None)
def stopping_time(n: int) -> int:
    """Return the number of steps to reach 1 from n (sequence length - 1).

    Results are cached so that sub-problems are not recomputed.

    Args:
        n: Starting positive integer.

    Returns:
        Number of steps (edges) in the hailstone sequence.
    """
    if n == 1:
        return 0
    if n % 2 == 0:
        return 1 + stopping_time(n // 2)
    return 1 + stopping_time(3 * n + 1)


def peak_value(n: int) -> int:
    """Return the maximum value reached in the hailstone sequence for n."""
    return max(hailstone_stream(n))


def verify_range(limit: int, verbose: bool = False) -> bool:
    """Verify the conjecture for all integers from 1 to limit (inclusive).

    Args:
        limit: Upper bound of integers to check.
        verbose: If True, print progress every 10 000 numbers.

    Returns:
        True if every number in the range eventually reaches 1.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")

    for n in range(1, limit + 1):
        if verbose and n % 10_000 == 0:
            print(f"  verified up to {n:,}")
        # stopping_time uses recursion + cache; reset stack limit if needed
        for term in hailstone_stream(n):
            if term == 1:
                break
        else:
            return False  # sequence never reached 1 (would be infinite loop)
    return True


def statistics(limit: int) -> dict:
    """Compute aggregate statistics over hailstone sequences for 1..limit.

    Args:
        limit: Upper bound (inclusive).

    Returns:
        Dictionary with keys:
          - verified        : bool, whether all sequences reached 1
          - max_steps       : int, longest stopping time found
          - max_steps_n     : int, the starting value with the longest sequence
          - max_peak        : int, highest value ever reached across all sequences
          - max_peak_n      : int, the starting value that produced the highest peak
          - mean_steps      : float, average stopping time
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")

    max_steps = 0
    max_steps_n = 1
    max_peak = 1
    max_peak_n = 1
    total_steps = 0

    for n in range(1, limit + 1):
        steps = 0
        current_peak = n
        for term in hailstone_stream(n):
            if term > current_peak:
                current_peak = term
            steps += 1
        steps -= 1  # number of edges, not nodes

        total_steps += steps

        if steps > max_steps:
            max_steps = steps
            max_steps_n = n

        if current_peak > max_peak:
            max_peak = current_peak
            max_peak_n = n

    return {
        "verified": True,
        "max_steps": max_steps,
        "max_steps_n": max_steps_n,
        "max_peak": max_peak,
        "max_peak_n": max_peak_n,
        "mean_steps": total_steps / limit,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Hailstone (Collatz) conjecture explorer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # sequence sub-command
    seq_p = sub.add_parser("seq", help="Print the hailstone sequence for a number")
    seq_p.add_argument("n", type=int, help="Starting integer")

    # verify sub-command
    ver_p = sub.add_parser("verify", help="Verify the conjecture up to a limit")
    ver_p.add_argument("limit", type=int, help="Upper bound (inclusive)")
    ver_p.add_argument("-v", "--verbose", action="store_true")

    # stats sub-command
    stat_p = sub.add_parser("stats", help="Show aggregate statistics up to a limit")
    stat_p.add_argument("limit", type=int, help="Upper bound (inclusive)")

    args = parser.parse_args()

    if args.cmd == "seq":
        seq = hailstone_sequence(args.n)
        print(f"Sequence for {args.n} ({len(seq)} terms, {len(seq)-1} steps):")
        print(" -> ".join(map(str, seq)))

    elif args.cmd == "verify":
        print(f"Verifying Collatz conjecture for n = 1 .. {args.limit:,} ...")
        result = verify_range(args.limit, verbose=args.verbose)
        if result:
            print(f"Conjecture holds for all integers up to {args.limit:,}.")
        else:
            print("A counterexample was found! (unexpected)")
        sys.exit(0 if result else 1)

    elif args.cmd == "stats":
        print(f"Computing statistics for n = 1 .. {args.limit:,} ...")
        s = statistics(args.limit)
        print(f"  All sequences reached 1 : {s['verified']}")
        print(f"  Longest sequence        : {s['max_steps']} steps  (n = {s['max_steps_n']})")
        print(f"  Highest peak value      : {s['max_peak']}  (n = {s['max_peak_n']})")
        print(f"  Mean stopping time      : {s['mean_steps']:.2f} steps")


if __name__ == "__main__":
    _main()
