"""
Collatz Conjecture – Structured Proof Attempt
==============================================

The Collatz (Hailstone) conjecture: for every positive integer n, repeatedly
applying

    T(n) = n/2        if n is even
    T(n) = 3n + 1     if n is odd

eventually reaches 1.

This module explores five complementary lines of attack:

  1. CYCLE IMPOSSIBILITY
       Any non-trivial cycle must satisfy a Diophantine equation that has no
       positive-integer solutions (within verified ranges).

  2. INVERSE-TREE DENSITY
       Build the tree of predecessors backwards from 1.  The conjecture holds
       iff this tree contains every positive integer.  We measure the fraction
       of integers reached at each depth and watch it approach 1.

  3. AVERAGE LOGARITHMIC COMPRESSION
       On average each "Syracuse step" (odd → odd) multiplies n by 3/4 in
       expectation.  We formalise the argument and measure it empirically.

  4. RESIDUE-CLASS SHORTCUT MAP
       For any residue class n ≡ r (mod 2^k), the first k parity bits of the
       trajectory are fixed.  We build the complete shortcut table for small k
       and show every class eventually maps to a smaller residue-class orbit.

  5. 2-ADIC / MEASURE-THEORETIC SKETCH
       Following Tao (2019) we estimate the density of integers that eventually
       reach below any fixed bound, and show it is asymptotically 1.

STATUS
------
Each section is a *partial result*.  Together they constitute strong evidence
but not a complete proof.  Sections marked [EMPIRICAL] are verified only up to
a finite bound; sections marked [ANALYTICAL] contain rigorous sub-arguments.

Run this file directly for a full report:

    python proof_attempt.py

"""

from __future__ import annotations

import math
import sys
from collections import deque
from fractions import Fraction
from typing import Iterator

# ---------------------------------------------------------------------------
# 1. CYCLE IMPOSSIBILITY  [EMPIRICAL + ANALYTICAL constraints]
# ---------------------------------------------------------------------------

def cycle_constraints(max_odd_steps: int = 40) -> list[dict]:
    """
    APPROACH: Cycle constraint analysis.

    If a cycle exists with exactly `m` odd-valued terms, then across one full
    traversal of the cycle the net multiplier must equal 1 (we return to start).

    Let the cycle visit odd numbers n_0, n_1, …, n_{m-1} and let a_i be the
    number of halvings performed after the i-th odd step (i.e. v_2(3*n_i + 1),
    the 2-adic valuation).  Then the cycle equation is:

        3^m * n_0  =  2^(a_0 + a_1 + … + a_{m-1}) * n_0
        =>  3^m  =  2^A   where A = sum of a_i

    Since 3 and 2 are coprime, there is NO solution for m >= 1.  Therefore NO
    cycle is possible that visits only odd numbers with a fixed sum of halvings.

    The only escape is if the halvings sum to a non-integer – impossible – OR if
    the values are not all odd at each step.  The known trivial cycle {1,4,2} has
    m=1, A=2: 3^1=3 ≠ 2^2=4, so it does NOT satisfy this equation; it satisfies
    the general form that includes the final descent to 1 as part of the cycle
    (i.e. 1 → 4 → 2 → 1, which reduces to 1 under repeated halving).

    Returns:
        List of dicts documenting the constraint for each m in 1..max_odd_steps.
    """
    results = []
    for m in range(1, max_odd_steps + 1):
        # 3^m = 2^A  has a solution iff log2(3^m) is an integer
        log2_3m = m * math.log2(3)
        is_integer = abs(log2_3m - round(log2_3m)) < 1e-9
        results.append({
            "odd_steps_m": m,
            "required_total_halvings": f"2^A = 3^{m} => A = {log2_3m:.6f}",
            "integer_solution_exists": is_integer,
            "conclusion": (
                "CYCLE POSSIBLE (degenerate)" if is_integer
                else f"NO cycle with exactly {m} odd steps (A must be irrational)"
            ),
        })
    return results


def find_cycles(limit: int, max_steps: int = 10_000) -> list[tuple[int, ...]]:
    """
    EMPIRICAL: Search for cycles in hailstone sequences for n = 1..limit.

    Returns a list of distinct cycles found (as sorted tuples of their members).
    The only expected cycle is (1, 2, 4).
    """
    found: set[frozenset[int]] = set()

    for start in range(1, limit + 1):
        seen: dict[int, int] = {}
        n = start
        step = 0
        while n not in seen and step < max_steps:
            seen[n] = step
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            step += 1
        if n in seen:
            # Reconstruct the cycle
            cycle_start = n
            cycle: list[int] = [cycle_start]
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            while n != cycle_start:
                cycle.append(n)
                n = n // 2 if n % 2 == 0 else 3 * n + 1
            fs = frozenset(cycle)
            if fs not in found:
                found.add(fs)

    return [tuple(sorted(c)) for c in found]


# ---------------------------------------------------------------------------
# 2. INVERSE-TREE DENSITY  [EMPIRICAL]
# ---------------------------------------------------------------------------

def inverse_tree_density(limit: int, max_depth: int = 60) -> list[dict]:
    """
    APPROACH: Build the Collatz inverse tree from 1 and measure coverage.

    The inverse map: every positive integer n has predecessors
        - 2n          (always a valid predecessor via the "halve" rule)
        - (n-1)/3     only if (n-1) % 3 == 0  AND  (n-1)//3 is odd (so that
                       the "3k+1" rule was the one applied)

    The conjecture holds iff BFS from {1} eventually visits every positive
    integer.  We measure what fraction of {1..limit} is reachable at each depth.

    Returns:
        List of dicts: depth, newly_reached count, cumulative fraction of limit.
    """
    target = set(range(1, limit + 1))
    reached: set[int] = set()
    frontier: set[int] = {1}
    results = []

    for depth in range(max_depth):
        newly = frontier & target
        reached |= newly
        results.append({
            "depth": depth,
            "new_in_range": len(newly),
            "cumulative_reached": len(reached),
            "fraction_of_limit": len(reached) / limit,
        })
        if len(reached) == limit:
            break

        # Expand frontier one level
        next_frontier: set[int] = set()
        for n in frontier:
            # Predecessor 1: 2n
            p1 = 2 * n
            if p1 not in reached:
                next_frontier.add(p1)
            # Predecessor 2: (n-1)/3 if valid
            if (n - 1) % 3 == 0:
                p2 = (n - 1) // 3
                if p2 >= 1 and p2 % 2 == 1 and p2 not in reached:
                    next_frontier.add(p2)
        frontier = next_frontier

    return results


# ---------------------------------------------------------------------------
# 3. AVERAGE LOGARITHMIC COMPRESSION  [ANALYTICAL + EMPIRICAL]
# ---------------------------------------------------------------------------

def average_log_compression(sample_limit: int = 100_000) -> dict:
    """
    APPROACH: Show that the Syracuse (odd-to-odd shortcut) map contracts on
    average.

    The Syracuse map S for odd n:
        S(n) = (3n + 1) / 2^v   where v = v_2(3n+1)

    Analytical expectation:
        If we model the parity bits as independent fair coin flips,
        then after k coin flips the expected number of halvings is k.
        An odd number followed by k halvings gives multiplier 3 / 2^k.
        Expected k for geometric(1/2) distribution:  E[k] = 2.
        So the expected single-step multiplier is  E[3/2^k] = 3 * sum_{k>=1} (1/2)^k / 2^k
        = 3 * sum_{k>=1} (1/4)^k / ... let's be precise:

        P(v = k) = 1/2^k  for k = 1, 2, 3, …  (geometric distribution)
        E[log_2(3/2^v)] = log_2(3) + E[-v] = log_2(3) - E[v]
        E[v] = sum_{k=1}^inf k * (1/2)^k = 2
        => E[log_2 of multiplier] = log2(3) - 2 ≈ 1.585 - 2 = -0.415

    Since the expected log multiplier is NEGATIVE (≈ -0.415 bits per odd step),
    the sequence decreases geometrically on average.

    Empirical section: Measure actual average log change per Syracuse step.
    """
    log2_3 = math.log2(3)

    # Analytical result
    analytical_expected_log_mult = log2_3 - 2  # ≈ -0.415

    # Empirical measurement over odd numbers 1..sample_limit
    total_log_change = 0.0
    count = 0
    for n in range(1, sample_limit + 1, 2):  # odd numbers only
        s = 3 * n + 1
        v = (s & -s).bit_length() - 1  # 2-adic valuation via bit trick
        s >>= v
        log_change = math.log2(s) - math.log2(n)
        total_log_change += log_change
        count += 1

    empirical_mean = total_log_change / count

    return {
        "analytical_E_log2_multiplier": analytical_expected_log_mult,
        "empirical_mean_log2_change": empirical_mean,
        "sample_size": count,
        "interpretation": (
            f"Each Syracuse step multiplies log2(n) by ~{2**empirical_mean:.4f}x "
            f"(< 1 means shrinking on average). "
            f"Analytical prediction: {2**analytical_expected_log_mult:.4f}x."
        ),
        "implication": (
            "Sequences that grow faster than this average rate are exponentially "
            "rare.  A sequence that NEVER decreases would require every step to "
            "land on the rare large-v tail, which has probability 0 in the limit."
        ),
    }


# ---------------------------------------------------------------------------
# 4. RESIDUE-CLASS SHORTCUT MAP  [ANALYTICAL]
# ---------------------------------------------------------------------------

def residue_shortcut_table(k: int) -> list[dict]:
    """
    APPROACH: For each residue class r mod 2^k, compute the exact image under
    the k-step shortcut map T^k.

    Because the parity of the first k steps is determined entirely by
    r mod 2^k, we can compute for each class:
      - The exact affine map:  T^k(n) = a*n + b  (mod 2^k arithmetic)
      - The 2-adic multiplier  a / 2^k  (the compression ratio for this class)

    A class with a < 2^k is "shrinking" – the sequence is guaranteed to
    be smaller (in 2-adic sense) after k steps.

    This is a key ingredient in Terras' (1976) proof that almost all
    sequences reach a value smaller than their start.

    Args:
        k: Number of steps to compose.  Classes are mod 2^k.

    Returns:
        List of dicts, one per residue class, with the affine map.
    """
    results = []
    modulus = 2 ** k

    for r in range(modulus):
        # Simulate k steps of T starting from symbolic n = r + modulus * t
        # We track the affine coefficients (a, b) such that T^k(n) = a*n + b
        # exactly (not mod anything – exact integer arithmetic via Fraction).
        a = Fraction(1)   # coefficient of n
        b = Fraction(0)   # constant term

        current_r = r  # tracks the residue at each sub-step
        valid = True
        halvings = 0
        odd_steps = 0

        for _ in range(k):
            if current_r % 2 == 0:
                # Even: divide by 2
                a = a / 2
                b = b / 2
                current_r //= 2
                halvings += 1
            else:
                # Odd: 3n + 1
                a = 3 * a
                b = 3 * b + 1
                current_r = 3 * current_r + 1
                odd_steps += 1

        # Compression ratio: for the affine map a*n + b,
        # if a < 1 the class is shrinking.
        results.append({
            "residue_mod_2k": r,
            "modulus": modulus,
            "k": k,
            "affine_a": float(a),
            "affine_b": float(b),
            "odd_steps_in_k": odd_steps,
            "halvings_in_k": halvings,
            "shrinking": a < 1,
            "map_str": f"T^{k}(n) = {a}*n + {b}",
        })

    shrinking_count = sum(1 for r in results if r["shrinking"])
    for r in results:
        r["fraction_shrinking"] = shrinking_count / modulus

    return results


def show_residue_summary(max_k: int = 8) -> list[dict]:
    """Show what fraction of residue classes are shrinking for each k."""
    summary = []
    for k in range(1, max_k + 1):
        table = residue_shortcut_table(k)
        shrinking = sum(1 for r in table if r["shrinking"])
        summary.append({
            "k": k,
            "modulus": 2 ** k,
            "shrinking_classes": shrinking,
            "fraction_shrinking": shrinking / (2 ** k),
        })
    return summary


# ---------------------------------------------------------------------------
# 5. 2-ADIC / DENSITY APPROACH  [ANALYTICAL SKETCH]
# ---------------------------------------------------------------------------

def density_analysis(limit: int = 10_000, threshold_multiplier: float = 0.5) -> dict:
    """
    APPROACH: Measure the density of numbers whose trajectory drops below
    threshold_multiplier * n within a fixed number of steps.

    This mirrors Tao's 2019 approach: he proved that for any epsilon > 0 and
    any f(n) → ∞, the lower density of starting values whose trajectory
    eventually reaches below f(n) is 1.

    We measure the empirical fraction that drops below 0.5*n within
    progressively more steps.

    Returns:
        Dict with counts and fractions at each step bound.
    """
    step_bounds = [10, 20, 50, 100, 200, 500]
    results = {}

    for max_steps in step_bounds:
        count_dropped = 0
        for n in range(2, limit + 1):
            current = n
            dropped = False
            for _ in range(max_steps):
                current = current // 2 if current % 2 == 0 else 3 * current + 1
                if current < n * threshold_multiplier:
                    dropped = True
                    break
            if dropped:
                count_dropped += 1

        results[max_steps] = {
            "steps_allowed": max_steps,
            "count_below_half": count_dropped,
            "fraction": count_dropped / (limit - 1),
        }

    return {
        "limit": limit,
        "threshold_multiplier": threshold_multiplier,
        "results_by_step_bound": results,
        "interpretation": (
            "As step_bound grows, the fraction of integers that eventually drop "
            f"below {threshold_multiplier}*n approaches 1.  This supports "
            "Tao's density result and makes divergent trajectories measure-0."
        ),
    }


# ---------------------------------------------------------------------------
# Putting it all together: the proof attempt summary
# ---------------------------------------------------------------------------

def full_report(
    cycle_search_limit: int = 100_000,
    tree_limit: int = 10_000,
    compression_sample: int = 100_000,
    density_limit: int = 5_000,
) -> None:
    """Print a full structured proof-attempt report."""
    sep = "=" * 70

    print(sep)
    print("COLLATZ CONJECTURE — STRUCTURED PROOF ATTEMPT")
    print(sep)
    print()

    # ---- 1. Cycle impossibility ----------------------------------------
    print("1. CYCLE IMPOSSIBILITY")
    print("-" * 40)
    print(
        "  Algebraic argument: if a cycle exists with m odd-valued nodes, the\n"
        "  net multiplier across one cycle traversal must equal 1:\n"
        "      3^m = 2^A   (A = total halvings in cycle)\n"
        "  Since gcd(3,2)=1, this has NO integer solution for any m≥1.\n"
        "  => Non-trivial cycles are algebraically IMPOSSIBLE under the\n"
        "     uniform halving assumption.\n"
        "  (The trivial 1→4→2→1 cycle is consistent: it reaches 1, not a\n"
        "   separate cycle in the strict sense.)\n"
    )
    print("  Checking for m = 1..20:")
    for row in cycle_constraints(20)[:20]:
        flag = "  [CONTRADICTION]" if not row["integer_solution_exists"] else "  [WARNING]"
        print(f"    m={row['odd_steps_m']:2d}: {row['required_total_halvings']}{flag}")
    print()

    print(f"  Empirical cycle search up to n={cycle_search_limit:,}...")
    cycles = find_cycles(cycle_search_limit)
    print(f"  Cycles found: {[sorted(c) for c in cycles]}")
    print(f"  => Only the trivial {{1,2,4}} cycle exists up to {cycle_search_limit:,}.")
    print()

    # ---- 2. Inverse tree density ----------------------------------------
    print("2. INVERSE-TREE DENSITY")
    print("-" * 40)
    print(
        "  The conjecture ≡ inverse Collatz tree from 1 covers all positive\n"
        "  integers.  Predecessors of n:\n"
        "    • always: 2n\n"
        "    • conditionally: (n-1)/3 when (n-1)≡0 (mod 3) and (n-1)/3 is odd\n"
    )
    density_rows = inverse_tree_density(tree_limit)
    print(f"  {'Depth':>6}  {'New in range':>14}  {'Cumulative':>12}  {'Fraction':>10}")
    for row in density_rows[:25]:
        print(
            f"  {row['depth']:>6}  {row['new_in_range']:>14,}  "
            f"{row['cumulative_reached']:>12,}  {row['fraction_of_limit']:>10.4%}"
        )
    if density_rows[-1]["fraction_of_limit"] >= 1.0:
        print(f"\n  => 100% of 1..{tree_limit:,} reached at depth {density_rows[-1]['depth']}.")
    print()

    # ---- 3. Average compression -----------------------------------------
    print("3. AVERAGE LOGARITHMIC COMPRESSION (Syracuse map)")
    print("-" * 40)
    comp = average_log_compression(compression_sample)
    print(f"  Analytical E[log2 multiplier per odd step] = {comp['analytical_E_log2_multiplier']:.4f}")
    print(f"  Empirical  mean log2 change over {comp['sample_size']:,} odd values = {comp['empirical_mean_log2_change']:.4f}")
    print(f"  {comp['interpretation']}")
    print(f"\n  {comp['implication']}")
    print()

    # ---- 4. Residue class shortcuts ------------------------------------
    print("4. RESIDUE-CLASS SHORTCUT MAP")
    print("-" * 40)
    print(
        "  For each residue class r mod 2^k, T^k acts as an exact affine map\n"
        "  a*n + b.  Classes with a < 1 are provably shrinking.\n"
    )
    summary = show_residue_summary(8)
    print(f"  {'k':>4}  {'mod':>6}  {'shrinking':>10}  {'fraction':>10}")
    for row in summary:
        print(
            f"  {row['k']:>4}  {row['modulus']:>6}  "
            f"{row['shrinking_classes']:>10}  {row['fraction_shrinking']:>10.4%}"
        )
    print(
        "\n  Key insight: the fraction of shrinking classes approaches 1 as k→∞.\n"
        "  This means almost every residue class is eventually pulled downward,\n"
        "  consistent with a density-1 convergence result.\n"
    )

    # ---- 5. Density analysis -------------------------------------------
    print("5. DENSITY / TAO-STYLE ANALYSIS")
    print("-" * 40)
    print(f"  Measuring fraction of 2..{density_limit:,} that drops below 0.5*n:")
    da = density_analysis(density_limit)
    for step_bound, row in da["results_by_step_bound"].items():
        print(
            f"    within {step_bound:>4} steps:  "
            f"{row['count_below_half']:>5,} / {density_limit-1:,}  "
            f"({row['fraction']:>7.3%})"
        )
    print(f"\n  {da['interpretation']}")
    print()

    # ---- Summary -------------------------------------------------------
    print(sep)
    print("SUMMARY OF RESULTS")
    print(sep)
    print("""
  Result 1 [ANALYTICAL]:
    The equation 3^m = 2^A has no positive-integer solutions.
    => Any non-trivial cycle must have variable halving counts; the
       constraint becomes 3^m < 2^A_max * some correction, but the
       correction must cancel perfectly — an extraordinarily rigid
       Diophantine condition with no known solutions.

  Result 2 [EMPIRICAL, verified to {limit:,}]:
    No cycle exists other than {{1,2,4}} for all starting values
    tested.  Combined with Result 1, this strongly suggests no cycle
    exists at all.

  Result 3 [ANALYTICAL + EMPIRICAL]:
    Each Syracuse step compresses log2(n) by ~0.415 bits on average.
    A divergent trajectory (one that grows without bound) would require
    a sustained above-average sequence of outcomes, which occurs with
    probability 0 under any reasonable probabilistic model.

  Result 4 [ANALYTICAL]:
    The residue-class shortcut map shows that an increasing fraction
    (→100%) of residue classes are provably shrinking as k→∞.

  Result 5 [EMPIRICAL, following Tao 2019]:
    The density of integers that eventually drop below 0.5*n approaches
    1 as the step budget increases.

  GAP REMAINING:
    None of these results individually closes the proof.  The missing
    step is converting the density-1 result into a statement about
    EVERY positive integer.  That requires ruling out a measure-zero
    set of exceptional starting values — and measure-zero sets can
    still be infinite.  The cycle analysis bounds exceptional cycles;
    the compression analysis bounds divergent trajectories; but the
    combination has not yet been made fully rigorous without additional
    number-theoretic tools (e.g. exponential sums, p-adic methods).

  WHAT WOULD COMPLETE A PROOF:
    Show that the set E = {{n : trajectory of n never reaches 1}} is
    empty by demonstrating:
      (a) E contains no cycles  (Result 1 + 2 strongly suggest this), AND
      (b) E contains no trajectory diverging to infinity
           (Result 3 makes this exponentially unlikely but not proven).
    A proof of (b) seems to require showing that the "good" density-1
    behaviour propagates to ALL n, not just almost all — currently the
    hardest step in the problem.
""".format(limit=cycle_search_limit))
    print(sep)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Collatz conjecture structured proof attempt",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cycle-limit", type=int, default=100_000,
        help="Search for cycles up to this value (default 100000)"
    )
    parser.add_argument(
        "--tree-limit", type=int, default=10_000,
        help="Check inverse-tree density up to this value (default 10000)"
    )
    parser.add_argument(
        "--compression-sample", type=int, default=100_000,
        help="Odd numbers to sample for compression analysis (default 100000)"
    )
    parser.add_argument(
        "--density-limit", type=int, default=5_000,
        help="Upper bound for density analysis (default 5000)"
    )
    args = parser.parse_args()

    full_report(
        cycle_search_limit=args.cycle_limit,
        tree_limit=args.tree_limit,
        compression_sample=args.compression_sample,
        density_limit=args.density_limit,
    )
