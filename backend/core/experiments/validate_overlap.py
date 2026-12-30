"""
backend/core/experiments/validate_overlap.py

Exact (brute-force) validation of sdm_core.overlap_fraction against
combinatorial ground truth, for small n. This checks the mathematical
correctness of the Monte Carlo methodology itself (truncated-binomial
sampling of a point in B_r(x) + hypergeometric overlap count) — not a
performance benchmark, a correctness check. Run this before trusting any
sweep numbers that come out of sdm_core.

Usage:
    cd backend
    python -m core.experiments.validate_overlap
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))


def exact_overlap_fraction(n: int, d: int, r: int) -> float:
    """
    |B_r(x) ∩ B_r(y)| / |B_r(x)| computed by brute-force enumeration of the
    full Hamming cube {0,1}^n, for two fixed points x=0 and y (a point at
    Hamming distance d from x). Only feasible for n <= ~22 (2^22 ≈ 4M
    iterations, a few seconds in pure Python via int.bit_count()).
    """
    if n > 22:
        raise ValueError("n too large for brute force (keep n <= 22 for this check)")
    if d > n:
        raise ValueError("d cannot exceed n")

    y = (1 << d) - 1  # point with the first d bits set, at Hamming distance d from 0
    ball_x_count = 0
    overlap_count = 0

    for z in range(1 << n):
        dz = z.bit_count()
        if dz <= r:
            ball_x_count += 1
            if (z ^ y).bit_count() <= r:
                overlap_count += 1

    return overlap_count / ball_x_count if ball_x_count else 0.0


def run_validation():
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        print("Continuing with exact-only output (no comparison column).")
        sdm_core = None

    # Small-n triples spanning: d=0 (identity), d small relative to r (heavy
    # overlap expected), d comparable to 2r (boundary case), d > 2r (should
    # be ~0 overlap once balls can no longer reach each other).
    cases = [
        (16, 0, 4),
        (16, 2, 4),
        (16, 4, 4),
        (16, 6, 4),
        (16, 8, 4),
        (18, 3, 6),
        (18, 6, 6),
        (18, 9, 6),
        (18, 12, 6),
        (20, 5, 8),
        (20, 10, 8),
        (20, 16, 8),
        (22, 4, 10),
        (22, 10, 10),
        (22, 18, 10),
    ]

    print(f"{'n':>4} {'d':>4} {'r':>4} {'exact':>10} {'mc_est':>10} {'abs_err':>10}")
    print("-" * 50)

    max_abs_err = 0.0
    for n, d, r in cases:
        t0 = time.perf_counter()
        exact = exact_overlap_fraction(n, d, r)
        t_exact = time.perf_counter() - t0

        if sdm_core is not None:
            mc = sdm_core.overlap_fraction(n=n, d=d, r=r, samples=50000, seed=0)
            abs_err = abs(exact - mc)
            max_abs_err = max(max_abs_err, abs_err)
            print(f"{n:>4} {d:>4} {r:>4} {exact:>10.4f} {mc:>10.4f} {abs_err:>10.4f}")
        else:
            print(f"{n:>4} {d:>4} {r:>4} {exact:>10.4f} {'--':>10} {'--':>10}")

    if sdm_core is not None:
        print(f"\nMax absolute error across all cases: {max_abs_err:.4f}")
        if max_abs_err > 0.02:
            print("⚠️  Error exceeds 0.02 — inspect the sampler before trusting sweep output.")
        else:
            print("✅ Within tolerance (< 0.02) for 50,000 samples/point.")
        print(
            "\nNote: this only validates small n. For the n~1024 range used in the "
            "actual sweep, correctness relies on the same code path plus Monte Carlo "
            "convergence — check convergence by re-running overlap_fraction at a fixed "
            "(n,d,r) with increasing `samples` and confirming the estimate stabilizes."
        )


def exact_sparse_overlap_fraction(n: int, x: int, y: int, p_addr: float, r: int) -> float:
    """
    Exact overlap fraction for SPARSE (per-bit Bernoulli(p_addr)) addresses,
    via weighted brute-force enumeration over the full Hamming cube. x, y
    are Python ints used as n-bit masks. Only feasible for small n (<=20).
    Ground truth for sdm_core.sparse_address_overlap_fraction.
    """
    if n > 20:
        raise ValueError("n too large for brute force (keep n <= 20 for this check)")

    p_x = 0.0
    p_both = 0.0
    for addr in range(1 << n):
        ones = addr.bit_count()
        weight = (p_addr ** ones) * ((1 - p_addr) ** (n - ones))
        dx = (addr ^ x).bit_count()
        if dx <= r:
            p_x += weight
            dy = (addr ^ y).bit_count()
            if dy <= r:
                p_both += weight

    return p_both / p_x if p_x > 0 else 0.0


def run_sparse_address_validation():
    """Validate sdm_core.sparse_address_overlap_fraction against exact
    weighted enumeration, for small n, across a range of p_addr, distance,
    and radius combinations."""
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return

    # (n, x, y, p_addr, r) — x, y as bit-position lists for readability,
    # converted to int masks below. p_addr=0.03 matches CALM's real address
    # sparsity; also testing 0.15 and 0.5 (recovers ~uniform) as sanity
    # anchors — 0.5 should approximately match plain overlap_fraction.
    cases = [
        (16, [0, 1], [2, 3], 0.03, 6),
        (16, [0, 1], [0, 3], 0.03, 6),
        (16, [0, 1, 2], [1, 2, 3, 4], 0.03, 8),
        (18, [0, 1, 2], [3, 4, 5], 0.15, 6),
        (18, [0, 1, 2], [0, 1, 5], 0.15, 6),
        (20, [0, 1, 2, 3], [2, 3, 4, 5], 0.5, 10),
        (20, list(range(6)), list(range(3, 9)), 0.03, 5),
    ]

    def bits_to_int(bits):
        v = 0
        for b in bits:
            v |= 1 << b
        return v

    print(f"{'n':>4} {'p_addr':>7} {'r':>4} {'exact':>10} {'mc_est':>10} {'abs_err':>10}")
    print("-" * 55)

    max_abs_err = 0.0
    for n, x_bits, y_bits, p_addr, r in cases:
        x = bits_to_int(x_bits)
        y = bits_to_int(y_bits)
        x_set, y_set = set(x_bits), set(y_bits)
        n11 = len(x_set & y_set)
        n10 = len(x_set - y_set)
        n01 = len(y_set - x_set)
        n00 = n - n11 - n10 - n01

        exact = exact_sparse_overlap_fraction(n, x, y, p_addr, r)
        mc = sdm_core.sparse_address_overlap_fraction(
            n11=n11, n10=n10, n01=n01, n00=n00, p_addr=p_addr, r=r, samples=100000, seed=0
        )
        abs_err = abs(exact - mc)
        max_abs_err = max(max_abs_err, abs_err)
        print(f"{n:>4} {p_addr:>7} {r:>4} {exact:>10.4f} {mc:>10.4f} {abs_err:>10.4f}")

    print(f"\nMax absolute error across all cases: {max_abs_err:.4f}")
    if max_abs_err > 0.02:
        print("⚠️  Error exceeds 0.02 — inspect sample_binomial_safe / the four-category split before trusting it.")
    else:
        print("✅ Within tolerance (< 0.02) for 100,000 samples/point.")


def exact_sparse_overlap_fraction_fixed_weight(n: int, w_addr: int, x: int, y: int, r: int) -> float:
    """
    Exact overlap fraction for FIXED-WEIGHT addresses (exactly w_addr bits
    set, uniform over all C(n, w_addr) such subsets) — the actual
    distribution _generate_addresses uses, via brute-force enumeration.
    Only feasible for small n (<=20, and C(n, w_addr) not too large).
    Ground truth for sdm_core.sparse_address_overlap_fraction_fixed_weight.
    """
    if n > 20:
        raise ValueError("n too large for brute force (keep n <= 20 for this check)")

    from itertools import combinations

    count_x = 0
    count_both = 0
    for positions in combinations(range(n), w_addr):
        addr = 0
        for p in positions:
            addr |= 1 << p
        dx = (addr ^ x).bit_count()
        if dx <= r:
            count_x += 1
            dy = (addr ^ y).bit_count()
            if dy <= r:
                count_both += 1

    return count_both / count_x if count_x > 0 else 0.0


def run_sparse_address_fixed_weight_validation():
    """Validate sdm_core.sparse_address_overlap_fraction_fixed_weight
    against exact enumeration over fixed-cardinality addresses — this is
    the model that actually matches CALM's real _generate_addresses, unlike
    the per-bit-independent version above."""
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return

    def bits_to_int(bits):
        v = 0
        for b in bits:
            v |= 1 << b
        return v

    # (n, w_addr, x_bits, y_bits, r) — keep C(n, w_addr) modest for runtime.
    cases = [
        (14, 3, [0, 1, 2], [3, 4, 5], 6),
        (14, 3, [0, 1, 2], [0, 1, 5], 6),
        (16, 4, [0, 1, 2, 3], [2, 3, 4, 5], 8),
        (16, 4, [0, 1, 2, 3], [4, 5, 6, 7], 8),
        (18, 5, list(range(5)), list(range(2, 7)), 8),
        (18, 5, list(range(5)), list(range(5, 10)), 8),
    ]

    print(f"{'n':>4} {'w':>4} {'r':>4} {'exact':>10} {'mc_est':>10} {'abs_err':>10}")
    print("-" * 50)

    max_abs_err = 0.0
    for n, w_addr, x_bits, y_bits, r in cases:
        x = bits_to_int(x_bits)
        y = bits_to_int(y_bits)
        x_set, y_set = set(x_bits), set(y_bits)
        n11 = len(x_set & y_set)
        n10 = len(x_set - y_set)
        n01 = len(y_set - x_set)
        n00 = n - n11 - n10 - n01

        exact = exact_sparse_overlap_fraction_fixed_weight(n, w_addr, x, y, r)
        mc = sdm_core.sparse_address_overlap_fraction_fixed_weight(
            n=n, w_addr=w_addr, n11=n11, n10=n10, n01=n01, n00=n00, r=r, samples=100000, seed=0
        )
        abs_err = abs(exact - mc)
        max_abs_err = max(max_abs_err, abs_err)
        print(f"{n:>4} {w_addr:>4} {r:>4} {exact:>10.4f} {mc:>10.4f} {abs_err:>10.4f}")

    print(f"\nMax absolute error across all cases: {max_abs_err:.4f}")
    if max_abs_err > 0.02:
        print("⚠️  Error exceeds 0.02 — inspect the sequential hypergeometric chain before trusting it.")
    else:
        print("✅ Within tolerance (< 0.02) for 100,000 samples/point.")


if __name__ == "__main__":
    run_validation()
    print("\n" + "=" * 55)
    print("Sparse-address overlap validation (per-bit independent — reference only)")
    print("=" * 55 + "\n")
    run_sparse_address_validation()
    print("\n" + "=" * 55)
    print("Sparse-address overlap validation (FIXED WEIGHT — matches real addresses)")
    print("=" * 55 + "\n")
    run_sparse_address_fixed_weight_validation()