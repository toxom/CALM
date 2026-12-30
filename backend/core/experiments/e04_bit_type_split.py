"""E-04: recall split by bit type (prototype bits vs individuating bits).

A stored item x in a cluster with reference mu_c has two kinds of active bits:
prototype bits (shared with mu_c) and individuating bits (unique to x). The
theory (I-46, I-47) predicts that individuating bits are lost first, at a
cluster size k_dist* = 1 + 1/O(gamma_c, r), while prototype bits survive far
longer, so that "blending" = prototype recovered, items lost.

For one cluster of k_c items at cohesion gamma_c this script writes all items,
reads each back with its own address, and reports per item:
  R_agg   recall over all active bits of x
  R_proto recall over active bits shared with the reference
  R_dist  recall over active bits not in the reference (None if there are none)
and, per (gamma_c, r), the exact prediction k_dist* from e01_exact_overlap at
the expected pairwise overlap  n11 = w * (gamma^2 + (1-gamma)^2 w / (n - w)).

Collapse criterion (fixed before the run): the k_c at which the seed-mean of
R_dist (or R_proto) crosses 0.5, by linear interpolation between grid points.

Run from backend/:  python -m core.experiments.e04_bit_type_split
Quick check:        python -m core.experiments.e04_bit_type_split --seeds 2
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

from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.cluster_utils import generate_clustered_patterns  # noqa: E402
from core.experiments.e01_exact_overlap import activation  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM = 1024
NUM_LOCATIONS = 1000
GAMMAS = (0.5, 0.7, 0.9)
R_VALUES = (56, 58, 60)
K_VALUES = tuple(range(1, 11))


def expected_n11(gamma, w):
    return w * (gamma ** 2 + (1 - gamma) ** 2 * w / (N_DIM - w))


def k_dist_star(gamma, r, w):
    n11 = int(round(expected_n11(gamma, w)))
    _, _, o = activation(N_DIM, w, w, w, n11, r)
    return (1 + 1 / o) if o else None, n11, o


def crossing(points, threshold=0.5):
    pts = sorted(points)
    for (k0, y0), (k1, y1) in zip(pts, pts[1:]):
        if y0 >= threshold > y1:
            return k0 + (y0 - threshold) / (y0 - y1) * (k1 - k0)
    return None


def one_trial(gamma, r, k_c, rng):
    w = sparse_weight(N_DIM, 0.03)
    sdm = SparseDistributedMemory(
        vector_dim=N_DIM, num_locations=NUM_LOCATIONS, access_radius=r,
        enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)),
    )
    reference, members = generate_clustered_patterns(N_DIM, w, gamma, k_c, rng=rng)
    for m in members:
        sdm.write(m)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    w = sparse_weight(N_DIM, 0.03)

    print(f"Exact predictions (n={N_DIM}, w={w}), k_dist* = 1 + 1/O at the expected pairwise overlap:")
    preds = {}
    for g in GAMMAS:
        for r in R_VALUES:
            k, n11, o = k_dist_star(g, r, w)
            preds[(g, r)] = k
            print(f"  gamma={g} r={r}: n11={n11} O={o:.4f} k_dist*={k:.2f}" if o else
                  f"  gamma={g} r={r}: n11={n11} O undefined")

    csv_path = get_csv_output_path("bit_type_split", "e04")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "gamma", "r", "k_c", "R_agg", "R_proto", "R_dist"])
        for seed in range(args.seeds):
            for g in GAMMAS:
                for r in R_VALUES:
                    for k in K_VALUES:
                        rng = np.random.default_rng([seed, int(g * 100), r, k])
                        a, p, d = one_trial(g, r, k, rng)
                        rows.append((seed, g, r, k, a, p, d))
                        writer.writerow([seed, g, r, k, "" if a is None else round(a, 4),
                                         "" if p is None else round(p, 4), "" if d is None else round(d, 4)])
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)")
    seconds = time.perf_counter() - start

    def seed_mean(g, r, k, col):
        v = [row[col] for row in rows if row[1] == g and row[2] == r and row[3] == k and row[col] is not None]
        return (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else (None, None)

    print("\nCrossing k_c where the seed-mean recall passes 0.5 (R_dist | R_proto | R_agg) vs k_dist*:")
    for g in GAMMAS:
        for r in R_VALUES:
            res = []
            for col in (6, 5, 4):
                pts = [(k, seed_mean(g, r, k, col)[0]) for k in K_VALUES]
                pts = [(k, v) for k, v in pts if v is not None]
                c = crossing(pts)
                res.append("none" if c is None else f"{c:.2f}")
            print(f"  gamma={g} r={r}: {' | '.join(res)}   (k_dist* = {preds[(g, r)]:.2f})")

    print("\nCurves at gamma=0.9, r=56 (seed mean +- sd): k_c, R_agg, R_proto, R_dist")
    for k in K_VALUES:
        cells = []
        for col in (4, 5, 6):
            m, s = seed_mean(0.9, 56, k, col)
            cells.append("n/a" if m is None else f"{m:.3f}+-{s:.3f}")
        print(f"  k={k:>2}: " + "  ".join(cells))

    write_manifest(csv_path, "e04_bit_type_split", {
        "vector_dim": N_DIM, "num_locations": NUM_LOCATIONS, "gammas": GAMMAS, "r_values": R_VALUES,
        "k_values": K_VALUES, "seeds": args.seeds, "enforce_min_activation": False,
        "address_weight": w, "pattern_weight": w,
        "criterion": "seed-mean recall crosses 0.5, linear interpolation over k_c",
        "k_dist_star": {f"{g}_{r}": round(v, 3) for (g, r), v in preds.items()},
    }, seconds)


if __name__ == "__main__":
    main()
