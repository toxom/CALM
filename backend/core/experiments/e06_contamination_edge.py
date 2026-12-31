"""E-06a: where does the prototype itself get lost? The contamination edge.

E-04 showed that individuating bits are lost at k_dist* = 1 + 1/O while prototype
bits survive (gamma_c >= 0.5). The regime theory (I-45, I-46) says the prototype
is lost when the aggregate sum changes sign:

  Sigma_agg = 1 + (k_c - 1) O(g, r) (2g - 1) - M p_r (1 - 2 w / n)

with g = round(gamma_c w) / w, k_c items in the cluster and M items from other
(independent) clusters. This script measures the R_proto crossing in two ways.

Part A  single cluster, gamma_c in {0.1, 0.2, 0.3, 0.4}: the bias 2g - 1 is
        negative, so Sigma_agg = 0 at k_proto* = 1 + 1/(O (1 - 2g)).
Part B  cluster of k_c = 4 at gamma_c in {0.7, 0.9} plus M background items
        from independent clusters: Sigma_agg = 0 at M* = Sigma(M = 0) / (p_r (1 - 2w/n)).

Predictions are printed first (and were recorded in the tracker before any run).
Criterion (fixed before the run): the seed-mean recall crosses 0.5, linear
interpolation over the grid. R_proto / R_dist / R_agg are recall over the active
bits of the cluster items that are shared with the cluster reference / not
shared / all, as in E-04.

Run from backend/:  python -m core.experiments.e06_contamination_edge
Quick check:        python -m core.experiments.e06_contamination_edge --seeds 2
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import (  # noqa: E402
    SparseDistributedMemory, child_rng, generate_sparse_vector, sparse_weight,
)
from core.sdm.cluster_utils import generate_clustered_patterns  # noqa: E402
from core.experiments.e01_exact_overlap import activation  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM = 1024
NUM_LOCATIONS = 1000
SPARSITY = 0.03
R_VALUES = (56, 58, 60)
A_GAMMAS = (0.1, 0.2, 0.3, 0.4)
A_K = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48)
B_GAMMAS = (0.7, 0.9)
B_KC = 4
B_M = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56)


def g_eff(gamma, w):
    return round(gamma * w) / w


def n11_expected(gamma, w):
    g = g_eff(gamma, w)
    return int(round(w * (g ** 2 + (1 - g) ** 2 * w / (N_DIM - w))))


def overlap(gamma, r, w):
    return activation(N_DIM, w, w, w, n11_expected(gamma, w), r)[2]


def k_dist_star(gamma, r, w):
    return 1 + 1 / overlap(gamma, r, w)


def k_proto_star(gamma, r, w):
    g = g_eff(gamma, w)
    return 1 + 1 / (overlap(gamma, r, w) * (1 - 2 * g))


def m_star(gamma, r, w, k_c=B_KC):
    g = g_eff(gamma, w)
    p_r = activation(N_DIM, w, w, w, 0, r)[0]
    sigma0 = 1 + (k_c - 1) * overlap(gamma, r, w) * (2 * g - 1)
    return sigma0 / (p_r * (1 - 2 * w / N_DIM))


def crossing(points, threshold=0.5):
    pts = sorted(points)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= threshold > y1:
            return x0 + (y0 - threshold) / (y0 - y1) * (x1 - x0)
    return None


def one_trial(gamma, r, k_c, n_background, rng):
    w = sparse_weight(N_DIM, SPARSITY)
    sdm = SparseDistributedMemory(
        vector_dim=N_DIM, num_locations=NUM_LOCATIONS, access_radius=r,
        enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)),
    )
    reference, members = generate_clustered_patterns(N_DIM, w, gamma, k_c, rng=rng)
    for m in members:
        sdm.write(m)
    for _ in range(n_background):
        sdm.write(generate_sparse_vector(N_DIM, SPARSITY, rng=rng))
    agg, proto, dist = [], [], []
    for m in members:
        out, _ = sdm.read(m)
        pred = np.asarray(out) == 1
        active = m == 1
        shared = active & (reference == 1)
        indiv = active & (reference == 0)
        agg.append(float(np.sum(active & pred) / np.sum(active)))
        if shared.any():
            proto.append(float(np.sum(shared & pred) / np.sum(shared)))
        if indiv.any():
            dist.append(float(np.sum(indiv & pred) / np.sum(indiv)))
    mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return mean(agg), mean(proto), mean(dist)


def fmt(v):
    return "" if v is None else round(v, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    w = sparse_weight(N_DIM, SPARSITY)

    print(f"Predictions (n={N_DIM}, w={w}, exact O from E-01):")
    print("  Part A  k_proto* = 1 + 1/(O (1-2g)),  k_dist* = 1 + 1/O")
    for g in A_GAMMAS:
        cells = "  ".join(f"r={r}: {k_proto_star(g, r, w):5.1f} / {k_dist_star(g, r, w):5.1f}" for r in R_VALUES)
        print(f"    gamma={g}: k_proto* / k_dist*   {cells}")
    print(f"  Part B  M* (k_c={B_KC} plus M independent background items)")
    for g in B_GAMMAS:
        cells = "  ".join(f"r={r}: {m_star(g, r, w):5.1f}" for r in R_VALUES)
        print(f"    gamma={g}: {cells}")

    csv_path = get_csv_output_path("contamination_edge", "e06a")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["part", "seed", "gamma", "r", "k_c", "M", "R_agg", "R_proto", "R_dist"])
        for seed in range(args.seeds):
            for g in A_GAMMAS:
                for r in R_VALUES:
                    for k in A_K:
                        rng = np.random.default_rng([1, seed, int(round(g * 100)), r, k])
                        a, p, d = one_trial(g, r, k, 0, rng)
                        rows.append(("A", seed, g, r, k, 0, a, p, d))
                        writer.writerow(["A", seed, g, r, k, 0, fmt(a), fmt(p), fmt(d)])
            for g in B_GAMMAS:
                for r in R_VALUES:
                    for m in B_M:
                        rng = np.random.default_rng([2, seed, int(round(g * 100)), r, m])
                        a, p, d = one_trial(g, r, B_KC, m, rng)
                        rows.append(("B", seed, g, r, B_KC, m, a, p, d))
                        writer.writerow(["B", seed, g, r, B_KC, m, fmt(a), fmt(p), fmt(d)])
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)")
    seconds = time.perf_counter() - start

    def seed_mean(part, g, r, x, col):
        xi = 4 if part == "A" else 5
        v = [row[col] for row in rows
             if row[0] == part and row[2] == g and row[3] == r and row[xi] == x and row[col] is not None]
        return (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else (None, None)

    def cross(part, g, r, grid, col):
        pts = [(x, seed_mean(part, g, r, x, col)[0]) for x in grid]
        return crossing([(x, v) for x, v in pts if v is not None])

    def show(c):
        return "none" if c is None else f"{c:.2f}"

    print("\nPart A: seed-mean recall crosses 0.5 at k_c (measured R_dist | R_proto  vs  predicted k_dist* | k_proto*):")
    for g in A_GAMMAS:
        for r in R_VALUES:
            print(f"  gamma={g} r={r}: {show(cross('A', g, r, A_K, 8))} | {show(cross('A', g, r, A_K, 7))}"
                  f"   vs   {k_dist_star(g, r, w):.2f} | {k_proto_star(g, r, w):.2f}")

    print("\nPart B: R_proto crosses 0.5 at M (measured vs predicted M*):")
    for g in B_GAMMAS:
        for r in R_VALUES:
            print(f"  gamma={g} r={r}: {show(cross('B', g, r, B_M, 7))}   vs   {m_star(g, r, w):.2f}")

    print("\nCurve, Part A gamma=0.3, r=58 (seed mean +- sd): k_c, R_agg, R_proto, R_dist")
    for k in A_K:
        cells = []
        for col in (6, 7, 8):
            m_, s_ = seed_mean("A", 0.3, 58, k, col)
            cells.append("n/a" if m_ is None else f"{m_:.3f}+-{s_:.3f}")
        print(f"  k={k:>2}: " + "  ".join(cells))

    write_manifest(csv_path, "e06_contamination_edge", {
        "vector_dim": N_DIM, "num_locations": NUM_LOCATIONS, "sparsity": SPARSITY, "r_values": R_VALUES,
        "part_a_gammas": A_GAMMAS, "part_a_k": A_K, "part_b_gammas": B_GAMMAS, "part_b_k_c": B_KC,
        "part_b_background_M": B_M, "seeds": args.seeds, "enforce_min_activation": False,
        "address_weight": w, "pattern_weight": w,
        "criterion": "seed-mean recall crosses 0.5, linear interpolation over the grid",
        "k_proto_star": {f"{g}_{r}": round(k_proto_star(g, r, w), 2) for g in A_GAMMAS for r in R_VALUES},
        "k_dist_star": {f"{g}_{r}": round(k_dist_star(g, r, w), 2) for g in A_GAMMAS for r in R_VALUES},
        "m_star": {f"{g}_{r}": round(m_star(g, r, w), 2) for g in B_GAMMAS for r in R_VALUES},
    }, seconds)


if __name__ == "__main__":
    main()
