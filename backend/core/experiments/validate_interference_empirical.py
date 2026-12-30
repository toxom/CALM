"""
backend/core/experiments/validate_interference_empirical.py

Independent, empirical cross-check on sdm_core's overlap model: does storing
a second pattern at Hamming distance d from a first pattern actually degrade
recall of the first, in the real SparseDistributedMemory implementation, in
a way that co-moves with sdm_core.overlap_fraction(n, d, r)?

This does NOT validate the same thing as validate_overlap.py — that script
checks the Monte Carlo estimator against combinatorial ground truth (a pure
geometry claim); this script checks that the geometry claim actually
predicts real recall degradation in the deployed SDM code (an empirical
claim). Both matter; neither substitutes for the other.

Usage:
    cd backend
    python -m core.experiments.validate_interference_empirical
"""
import sys
import json
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent.parent.parent))
from core.sdm.memory import SparseDistributedMemory, generate_sparse_vector, sparse_weight, child_rng


def measure_empirical_interference(
    vector_dim, num_locations, r, distances, trials=20, seed=0,
    target_sparsity=0.03, y_reinforce=1,
):
    """
    For each target inter-pattern distance d: store pattern x, measure its
    recall quality, then store a second pattern y exactly d bits away
    (written `y_reinforce` times, to strengthen the competing signal above
    single-write noise) and re-measure recall of x. The drop in match ratio
    is the empirical interference signal that sdm_core.overlap_fraction is
    meant to predict.

    IMPORTANT: x is generated sparse (target_sparsity, default 0.03) to match
    SparseDistributedMemory's own hard-coded address sparsity. A dense random
    x (~50% ones) sits at Hamming distance ~n/2 from every hard location
    regardless of r, so read() finds nothing and silently returns zeros for
    every query — that floor effect produced the first all-zero run, not a
    real absence of interference.

    With sparse x AND sparse addresses, a single competing write is weak:
    most bit positions agree (both 0) and reinforce rather than conflict, so
    a single write of y barely moves recall of x. y_reinforce > 1 amplifies
    the competing signal so the trend is visible above per-trial noise.
    """
    rng = np.random.default_rng(seed)
    results = []

    for d in distances:
        degradations = []
        for _ in range(trials):
            trial_rng = child_rng(rng)  # seeds this trial's hard locations and x
            sdm = SparseDistributedMemory(
                vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                seed=int(trial_rng.integers(2**32)),
            )
            x = generate_sparse_vector(vector_dim, sparsity=target_sparsity, rng=trial_rng)

            flip_idx = rng.choice(vector_dim, size=min(d, vector_dim), replace=False)
            y = x.copy()
            y[flip_idx] = 1 - y[flip_idx]

            sdm.write(x)
            recalled_before, _ = sdm.read(x)
            match_before = np.mean(x == recalled_before)

            for _ in range(y_reinforce):
                sdm.write(y)
            recalled_after, _ = sdm.read(x)
            match_after = np.mean(x == recalled_after)

            degradations.append(float(match_before - match_after))

        results.append(
            {
                "distance": d,
                "mean_degradation": float(np.mean(degradations)),
                "std_degradation": float(np.std(degradations)),
                "trials": trials,
            }
        )

    return results


def measure_empirical_activation_overlap(
    vector_dim, num_locations, r, distances, trials=50, seed=0, target_sparsity=0.03
):
    """
    Directly measure |activated(x) ∩ activated(y)| / |activated(x)| against
    the SDM's own real hard-location addresses — bypassing write/read/
    threshold entirely. This is the SAME quantity sdm_core's overlap models
    compute, measured empirically instead of via Monte Carlo, with no
    confound from accumulate-and-threshold nonlinearity or write-strength
    imbalance. Compare this against a model's overlap fraction, not
    match-ratio degradation — degradation is a downstream, non-linear
    function of this overlap, not the same thing as it.

    Also returns, per distance, the (n11, n10, n01, n00) bit-agreement
    counts from the LAST trial at that distance — needed to call
    sdm_core.sparse_address_overlap_fraction with the real bit-overlap
    structure rather than an abstract distance d.
    """
    rng = np.random.default_rng(seed)
    results = []
    bit_counts = []
    for d in distances:
        fracs = []
        last_counts = None
        for _ in range(trials):
            trial_rng = child_rng(rng)  # seeds this trial's hard locations and x
            sdm = SparseDistributedMemory(
                vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                seed=int(trial_rng.integers(2**32)),
            )
            x = generate_sparse_vector(vector_dim, sparsity=target_sparsity, rng=trial_rng)
            flip_idx = rng.choice(vector_dim, size=min(d, vector_dim), replace=False)
            y = x.copy()
            y[flip_idx] = 1 - y[flip_idx]

            dist_x = np.array([np.sum(x != addr) for addr in sdm.addresses])
            dist_y = np.array([np.sum(y != addr) for addr in sdm.addresses])
            activated_x = dist_x <= r
            activated_y = dist_y <= r

            n_x = int(activated_x.sum())
            if n_x == 0:
                continue
            overlap = int(np.logical_and(activated_x, activated_y).sum())
            fracs.append(overlap / n_x)

            last_counts = (
                int(np.sum((x == 1) & (y == 1))),
                int(np.sum((x == 1) & (y == 0))),
                int(np.sum((x == 0) & (y == 1))),
                int(np.sum((x == 0) & (y == 0))),
            )

        results.append({
            "distance": d,
            "mean_overlap": float(np.mean(fracs)) if fracs else None,
            "std": float(np.std(fracs)) if fracs else None,
            "n_valid_trials": len(fracs),
        })
        bit_counts.append(last_counts)
    return results, bit_counts


def compare_activation_overlap_against_model(results, x_examples, vector_dim, r, w_addr=None):
    """Apples-to-apples comparison against the FIXED-WEIGHT sparse-address
    model, which matches SparseDistributedMemory's real address generation
    exactly (np.random.choice(..., replace=False) — a fixed cardinality,
    not per-bit-independent Bernoulli). The per-bit-independent version
    predicted the right mean distance but badly underestimated variance
    (std≈7.5 predicted vs. std≈1.8-2.1 observed), enough to flip a
    near-threshold prediction from ~68% to ~100% overlap. x_examples
    supplies one representative (n11, n10, n01, n00) tuple per distance."""
    if w_addr is None:
        w_addr = sparse_weight(vector_dim, 0.03)
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built — printing empirical results only.")
        print(json.dumps(results, indent=2))
        return

    print(f"{'d':>6} {'model_overlap':>16} {'empirical_overlap':>18} {'std':>10}")
    print("-" * 54)
    for row, (n11, n10, n01, n00) in zip(results, x_examples):
        d = row["distance"]
        model = sdm_core.sparse_address_overlap_fraction_fixed_weight(
            n=vector_dim, w_addr=w_addr, n11=n11, n10=n10, n01=n01, n00=n00,
            r=r, samples=50000, seed=0,
        )
        emp = row["mean_overlap"]
        emp_str = f"{emp:.8f}" if emp is not None else "n/a"
        std_str = f"{row['std']:.6f}" if row["std"] is not None else "n/a"
        print(f"{d:>6} {model:>16.8f} {emp_str:>18} {std_str:>10}")

    print(
        "\nBoth columns now use the FIXED-WEIGHT address assumption that matches "
        "_generate_addresses exactly (not an approximation of it). This should "
        "track the empirical column much more closely than either earlier model."
    )


def debug_single_case(vector_dim, num_locations, r, d, seed=0, target_sparsity=0.03):
    """
    Ground-truth dump for one (d, r) case: actual weights of x and y, and
    the real distance distribution from x/y to the SDM's 1000 addresses.
    Use this when a model-vs-empirical cell looks surprising (e.g. exactly
    1.0 with zero variance) — printing real numbers beats guessing further.
    """
    rng = np.random.default_rng(seed)
    trial_rng = child_rng(rng)
    sdm = SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                                  seed=int(trial_rng.integers(2**32)))
    x = generate_sparse_vector(vector_dim, sparsity=target_sparsity, rng=trial_rng)
    flip_idx = rng.choice(vector_dim, size=min(d, vector_dim), replace=False)
    y = x.copy()
    y[flip_idx] = 1 - y[flip_idx]

    dist_x = np.array([np.sum(x != addr) for addr in sdm.addresses])
    dist_y = np.array([np.sum(y != addr) for addr in sdm.addresses])

    n11 = int(np.sum((x == 1) & (y == 1)))
    n10 = int(np.sum((x == 1) & (y == 0)))
    n01 = int(np.sum((x == 0) & (y == 1)))
    n00 = vector_dim - n11 - n10 - n01

    print(f"d={d}, r={r}")
    print(f"  weight(x)={int(x.sum())}, weight(y)={int(y.sum())}")
    print(f"  n11={n11} n10={n10} n01={n01} n00={n00}")
    print(f"  dist_x: mean={dist_x.mean():.2f} std={dist_x.std():.2f} min={dist_x.min()} max={dist_x.max()}")
    print(f"  dist_y: mean={dist_y.mean():.2f} std={dist_y.std():.2f} min={dist_y.min()} max={dist_y.max()}")
    n_x = int((dist_x <= r).sum())
    n_both = int(np.logical_and(dist_x <= r, dist_y <= r).sum())
    print(f"  activated by x: {n_x}/{num_locations}, also activated by y: {n_both}/{n_x if n_x else 1}")
    print(f"  addresses within r of x: distances sorted (first 10) = {sorted(dist_x)[:10]}")
    print(f"  same addresses' distance to y = {[int(dist_y[i]) for i in np.argsort(dist_x)[:10]]}")


def find_working_radius(vector_dim, num_locations, seed=0):
    """
    Sanity probe: store and immediately re-read a single sparse pattern at a
    few candidate radii, report match_ratio for each. Pick the smallest r
    that gets close to match_ratio ~1.0 as the operating point for the real
    interference sweep below, rather than guessing r blind.
    """
    rng = np.random.default_rng(seed)
    candidates = [20, 40, 60, 80, 100, 150, 200, 300, 400, 512]
    print(f"{'r':>6} {'match_ratio (self-recall)':>28}")
    print("-" * 36)
    for r in candidates:
        trial_rng = child_rng(rng)
        sdm = SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                                      seed=int(trial_rng.integers(2**32)))
        x = generate_sparse_vector(vector_dim, sparsity=0.03, rng=trial_rng)
        sdm.write(x)
        recalled, _ = sdm.read(x)
        match = float(np.mean(x == recalled))
        print(f"{r:>6} {match:>28.4f}")


if __name__ == "__main__":
    vector_dim = 1024
    num_locations = 1000
    w_addr = sparse_weight(vector_dim, 0.03)  # matches _generate_addresses' hardcoded target_sparsity

    print("Step 1: probing for a working radius (self-recall, no interference yet)\n")
    find_working_radius(vector_dim, num_locations)

    # r=150 saturated activation overlap at 1.0 out to d~75 (natural sparse-
    # to-sparse address distance is ~58, tightly concentrated std~1.8-2.1
    # since addresses are FIXED-weight, not per-bit independent — r=150 is
    # far past that scale, everything activates). r=70 sits right at the
    # natural transition instead.
    r = 70
    distances = [5, 10, 20, 30, 50, 75, 100, 150, 200]

    print(f"\nStep 2: direct activation-overlap check (n={vector_dim}, r={r}, w_addr={w_addr})")
    print("Compared against the FIXED-WEIGHT sparse-address model, matching real address generation:\n")
    overlap_results, bit_counts = measure_empirical_activation_overlap(
        vector_dim=vector_dim, num_locations=num_locations, r=r, distances=distances, trials=50,
    )
    compare_activation_overlap_against_model(overlap_results, bit_counts, vector_dim, r, w_addr=w_addr)

    print(f"\nStep 3 (secondary, informational): end-to-end match-ratio degradation")
    print("Note: this reflects overlap PLUS write-strength dynamics PLUS thresholding,")
    print("not overlap alone — don't expect it to match Step 2's shape exactly.\n")
    degradation_results = measure_empirical_interference(
        vector_dim=vector_dim, num_locations=num_locations, r=r, distances=distances,
        trials=50, y_reinforce=1,  # symmetric strength — asymmetric reinforce makes this deterministic/trivial
    )
    for row in degradation_results:
        print(row)