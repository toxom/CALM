"""E-06b: radius sweep of the contamination edge (r = 54 to 62) and the joint-law predictor.

E-06a measured where seed-mean recall of the distinguishing bits (R_dist) and of the
prototype bits (R_proto) crosses 0.5 for a single cluster (gamma_c < 0.5) and compared
with k_dist* = 1 + 1/O and k_proto* = 1 + 1/(O (1 - 2g)), O taken at the mean n11. That
closed form missed at gamma 0.3 to 0.4. Here the sums are averaged over the exact pair law
n11 = a + b, a ~ Hyp(w, s, s), b ~ Hyp(n - w, w - s, w - s):

  C_agg  = E[O (2a/s - 1)]       k_proto* = 1 - 1/C_agg
  C_dist = E[O (2b/(w-s) - 1)]   k_dist*  = 1 - 1/C_dist

Predictions were recorded in the tracker (Experiments, E-06b) before any run.
Criterion: seed-mean recall crosses 0.5, linear interpolation over the grid.

Run from backend/:  python -m core.experiments.e06b_radius_sweep
Quick check:        python -m core.experiments.e06b_radius_sweep --seeds 2 --quick
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import sparse_weight  # noqa: E402
from core.experiments.e01_exact_overlap import activation  # noqa: E402
from core.experiments.e03_crosstalk import hyp  # noqa: E402
from core.experiments.e06_contamination_edge import (  # noqa: E402
    N_DIM, NUM_LOCATIONS, SPARSITY, crossing, fmt, one_trial,
)
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

GAMMAS = (0.1, 0.2, 0.3, 0.4)
RADII = (54, 55, 56, 57, 58, 59, 60, 61, 62)


def joint_sums(gamma, r, w):
    s = round(gamma * w)
    o_mean = c_agg = c_dist = 0.0
    for a in range(s + 1):
        pa = hyp(w, s, s, a)
        for b in range(w - s + 1):
            p = pa * hyp(N_DIM - w, w - s, w - s, b)
            o = activation(N_DIM, w, w, w, a + b, r)[2]
            o_mean += p * o
            c_agg += p * o * (2 * a / s - 1)
            c_dist += p * o * (2 * b / (w - s) - 1)
    return o_mean, c_agg, c_dist


def predictions(gamma, r, w):
    o, ca, cd = joint_sums(gamma, r, w)
    return (1 - 1 / cd if cd < 0 else math.inf), (1 - 1 / ca if ca < 0 else math.inf), 1 + 1 / o


def grid_for(k_proto):
    top = max(6, int(math.ceil(1.5 * k_proto)))
    if top <= 12:
        return tuple(range(1, top + 1))
    pts = {1, 2, 3, 4}
    n_pts = 16
    for i in range(n_pts + 1):
        pts.add(int(round(top * i / n_pts)))
    return tuple(sorted(p for p in pts if p >= 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="gamma 0.3 and r 56/60 only")
    args = parser.parse_args()
    w = sparse_weight(N_DIM, SPARSITY)
    gammas = (0.3,) if args.quick else GAMMAS
    radii = (56, 60) if args.quick else RADII

    pred, grids = {}, {}
    print("Predictions (joint law): k_dist* | k_proto*   (1 + 1/O)")
    for g in gammas:
        for r in radii:
            kd, kp, k1 = predictions(g, r, w)
            pred[(g, r)] = (kd, kp)
            grids[(g, r)] = grid_for(kp)
            print(f"  gamma={g} r={r}: {kd:7.2f} | {kp:7.2f}   ({k1:.2f})  grid {len(grids[(g, r)])} pts to {grids[(g, r)][-1]}")

    csv_path = get_csv_output_path("contamination_edge", "e06b")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "gamma", "r", "k_c", "R_agg", "R_proto", "R_dist"])
        for seed in range(args.seeds):
            for g in gammas:
                for r in radii:
                    for k in grids[(g, r)]:
                        rng = np.random.default_rng([6, seed, int(round(g * 100)), r, k])
                        a, p, d = one_trial(g, r, k, 0, rng)
                        rows.append((seed, g, r, k, a, p, d))
                        writer.writerow([seed, g, r, k, fmt(a), fmt(p), fmt(d)])
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)", flush=True)
    seconds = time.perf_counter() - start

    def seed_mean(g, r, k, col):
        v = [row[col] for row in rows if row[1] == g and row[2] == r and row[3] == k and row[col] is not None]
        return float(np.mean(v)) if v else None

    def cross(g, r, col):
        pts = [(k, seed_mean(g, r, k, col)) for k in grids[(g, r)]]
        return crossing([(k, v) for k, v in pts if v is not None])

    def show(c):
        return "none" if c is None else f"{c:.2f}"

    def step_at(g, r, x):
        grid = grids[(g, r)]
        if x is None or math.isinf(x):
            return None
        for k0, k1 in zip(grid, grid[1:]):
            if k0 <= x <= k1:
                return k1 - k0
        return grid[-1] - grid[-2] if len(grid) > 1 else 1

    print("\nCrossing of seed-mean recall at 0.5: measured R_dist | R_proto  vs  predicted (joint law), offset, tolerance")
    results = {}
    for g in gammas:
        for r in radii:
            md, mp = cross(g, r, 6), cross(g, r, 5)
            pd_, pp = pred[(g, r)]
            line = f"  gamma={g} r={r}: {show(md)} | {show(mp)}   vs   {pd_:.2f} | {pp:.2f}"
            hits = []
            for name, m, p in (("dist", md, pd_), ("proto", mp, pp)):
                if m is None:
                    hits.append(None)
                    continue
                tol = max(1.0, step_at(g, r, p) or 1)
                hits.append(abs(m - p) <= tol)
                line += f"   {name} {m - p:+.2f} (tol {tol:g}) {'ok' if hits[-1] else 'MISS'}"
            results[(g, r)] = (md, mp, hits)
            print(line)

    print("\nClaim (a): r = 54, 56, 58 cells inside tolerance")
    cells = [(g, r) for g in gammas for r in (54, 56, 58) if (g, r) in results]
    ok = sum(all(h for h in results[c][2] if h is not None) for c in cells)
    print(f"  {ok} of {len(cells)} cells (both R_dist and R_proto)")
    print("Claim (b): equal-m radius pairs (54/55, 56/57, 58/59, 60/61) agree within the tolerance")
    for g in gammas:
        for r in (54, 56, 58, 60):
            if (g, r) in results and (g, r + 1) in results:
                a, b = results[(g, r)], results[(g, r + 1)]
                diffs = [abs(x - y) for x, y in zip(a[:2], b[:2]) if x is not None and y is not None]
                print(f"  gamma={g} r={r}/{r + 1}: max |difference| {max(diffs):.2f}" if diffs else f"  gamma={g} r={r}/{r + 1}: n/a")
    print("Claim (c): r = 60, 62 miss for gamma 0.3, 0.4 (predicted miss)")
    for g in gammas:
        for r in (60, 62):
            if (g, r) in results and g >= 0.3:
                print(f"  gamma={g} r={r}: R_proto hits={results[(g, r)][2][1]}")

    write_manifest(csv_path, "e06b_radius_sweep", {
        "vector_dim": N_DIM, "num_locations": NUM_LOCATIONS, "sparsity": SPARSITY, "radii": radii,
        "gammas": gammas, "seeds": args.seeds, "address_weight": w, "pattern_weight": w,
        "enforce_min_activation": False,
        "predictions_k_dist_k_proto": {f"{g}_{r}": [round(v, 2) for v in pred[(g, r)]] for g in gammas for r in radii},
        "grids": {f"{g}_{r}": list(grids[(g, r)]) for g in gammas for r in radii},
    }, seconds)


if __name__ == "__main__":
    main()
