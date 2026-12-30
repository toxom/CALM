"""E-05: pooled collapse threshold, 1 vs 4 clusters, with the generator's real overlap.

Part 1 measures n11 (shared ones) over pairs of items from the generator at
cohesion 0 and compares it with the two baselines of the theory. Items at
cohesion 0 are w ones drawn uniformly from the n - w positions outside the
cluster reference, so the expected pair is "independent given the
reference": n11 ~ Hypergeometric(n - w, w, w), mean w^2 / (n - w) ~ 0.97.

Part 2 sweeps the pooled item count N for C = 1 and C = 4 clusters at
r = 56, 58, 60, with many seeds. Collapse criterion (fixed before the run):
N_c is the N at which the mean active-bit recall crosses 0.5 (linear
interpolation between grid points, per seed). N values are multiples of 4 so
C = 4 has N / 4 items per cluster with nothing dropped.

Run from backend/:  python -m core.experiments.e05_pooled_threshold
Quick check:        python -m core.experiments.e05_pooled_threshold --seeds 2 --pairs 20
"""
import argparse
import csv
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.cluster_utils import generate_clustered_patterns  # noqa: E402
from core.sdm.memory import sparse_weight  # noqa: E402
from capacity_experiment import run_single_trial  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM = 1024
NUM_LOCATIONS = 1000
CROSS_COHESION = 0.05
R_VALUES = (56, 58, 60)
CLUSTERS = (1, 4)
N_VALUES = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40)


def hypergeom_pmf(k, population, w):
    return comb(w, k) * comb(population - w, w - k) / comb(population, w)


def n11_histogram(n_refs, n_items, w, rng):
    """Pairwise n11 over items of one cluster at cohesion 0."""
    counts = {}
    total = 0
    for _ in range(n_refs):
        _, members = generate_clustered_patterns(N_DIM, w, 0.0, n_items, rng=rng)
        m = np.array(members)
        overlap = m @ m.T
        iu = np.triu_indices(n_items, k=1)
        for v in overlap[iu]:
            counts[int(v)] = counts.get(int(v), 0) + 1
            total += 1
    return counts, total


def crossing(points, threshold=0.5):
    """First downward crossing of threshold along ascending N, or None."""
    pts = sorted(points)
    for (n0, y0), (n1, y1) in zip(pts, pts[1:]):
        if y0 >= threshold > y1:
            return n0 + (y0 - threshold) / (y0 - y1) * (n1 - n0)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=200, help="reference draws for the n11 histogram")
    args = parser.parse_args()

    w = sparse_weight(N_DIM, 0.03)

    # ---- Part 1: n11 histogram
    print(f"Part 1: pairwise n11 at cohesion 0 (n={N_DIM}, w={w}), {args.pairs} references x 30 items")
    counts, total = n11_histogram(args.pairs, 30, w, np.random.default_rng(0))
    mean_n11 = sum(k * c for k, c in counts.items()) / total
    print(f"  measured mean n11 = {mean_n11:.3f} over {total} pairs")
    print(f"  expected: independent given the reference {w * w / (N_DIM - w):.3f}, "
          f"independent over all positions {w * w / N_DIM:.3f}, disjoint 0.000")
    print(f"  {'n11':>4} {'measured':>10} {'hypergeom(n-w)':>16}")
    for k in range(0, max(counts) + 1):
        print(f"  {k:>4} {counts.get(k, 0) / total:>10.4f} {hypergeom_pmf(k, N_DIM - w, w):>16.4f}")

    # ---- Part 2: pooled sweep
    configs = [(N, C, r) for N in N_VALUES for C in CLUSTERS for r in R_VALUES]
    print(f"\nPart 2: {len(configs)} configs x {args.seeds} seeds, 1 trial per seed")
    csv_path = get_csv_output_path("pooled_threshold", "e05")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "pooled_N", "num_clusters", "r", "mean_active_recall", "frac_recall_failure"])
        for seed in range(args.seeds):
            for N, C, r in configs:
                rng = np.random.default_rng([seed, N, C, r])
                results, _ = run_single_trial(N_DIM, NUM_LOCATIONS, N, 0.0, r, C, CROSS_COHESION, rng)
                rec = float(np.mean([x["active_bit_recall"] for x in results]))
                fail = float(np.mean([x["recall_failure"] for x in results]))
                writer.writerow([seed, N, C, r, round(rec, 4), round(fail, 4)])
                rows.append((seed, N, C, r, rec, fail))
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)")
    seconds = time.perf_counter() - start

    # ---- Summary
    print("\nCollapse point N_c (mean active recall crosses 0.5), per seed, mean +- sd:")
    for C in CLUSTERS:
        for r in R_VALUES:
            cs = []
            for seed in range(args.seeds):
                pts = [(N, rec) for s, N, c, rr, rec, _ in rows if s == seed and c == C and rr == r]
                cs.append(crossing(pts))
            ok = [c for c in cs if c is not None]
            if ok:
                print(f"  C={C} r={r}: {np.mean(ok):.2f} +- {np.std(ok, ddof=1) if len(ok) > 1 else 0:.2f} "
                      f"({len(ok)}/{args.seeds} seeds cross)")
            else:
                print(f"  C={C} r={r}: no crossing (recall already below 0.5 at N={N_VALUES[0]}, or never)")
    print("\nMean active recall over seeds by pooled N (C=1 | C=4), r=56:")
    for N in N_VALUES:
        a = [rec for s, n, c, rr, rec, _ in rows if n == N and c == 1 and rr == 56]
        b = [rec for s, n, c, rr, rec, _ in rows if n == N and c == 4 and rr == 56]
        print(f"  N={N:>3}: {np.mean(a):.3f} +- {np.std(a, ddof=1):.3f} | {np.mean(b):.3f} +- {np.std(b, ddof=1):.3f}")

    write_manifest(csv_path, "e05_pooled_threshold", {
        "vector_dim": N_DIM, "num_locations": NUM_LOCATIONS, "pooled_N_values": N_VALUES,
        "num_clusters": CLUSTERS, "r_values": R_VALUES, "cohesion": 0.0, "cross_cohesion": CROSS_COHESION,
        "seeds": args.seeds, "collapse_criterion": "mean active-bit recall crosses 0.5, linear interpolation",
        "enforce_min_activation": False, "address_weight": w, "pattern_weight": w,
        "n11_mean_measured": round(mean_n11, 4), "n11_pairs": total,
    }, seconds)


if __name__ == "__main__":
    main()
