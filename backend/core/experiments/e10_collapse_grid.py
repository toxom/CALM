"""E-10: collapse point of a pooled memory on a unit-step grid, against the exact prediction.

E-05 measured the pooled collapse on a grid of multiples of 4 and found it about 1 above
1 + 1/p_r at r = 56 (17.6 to 17.9 against 16.71) and about 0.9 above at r = 58 (6.05 against
5.15). Hypotheses (I-13, I-49): (a) the mean accumulator of a set bit is
1 - (N-1) * O * (1 - 2q), so the zero is k* = 1 + 1/(O (1 - 2q)), not 1 + 1/O, with the
generator's pairwise activation overlap O and bit rate q = w/(n-w); (b) the r = 58 offset is an
artefact of interpolating over steps of 4. This script measures C = 1 (cohesion 0) at unit steps of
N and C = 4 at r = 56, and prints the predictions first.

Predictions (computed below before any run): the generator draws a cohesion-0 item as w ones from the
n - w positions outside the reference, so the pairwise overlap is n11 ~ Hypergeometric(n - w, w, w);
O_gen = E[O(n11, r)] from e01_exact_overlap, q_eff = w / (n - w), H = L * p_r.
  mean(N) = H * (1 - (N-1) O_gen (1 - 2 q_eff))
  var(N)  = (N-1) * (H O_gen (1 - O_gen) + 4 q_eff (1 - q_eff) H^2 O_gen^2)
  recall(N) ~ Phi(mean / sqrt(var)),   k*_gen = 1 + 1/(O_gen (1 - 2 q_eff)).

Criteria (fixed before the run):
  r = 56: mean over seeds of the per-seed 0.5 crossing within 0.4 of k*_gen; the seed-mean recall at
          N = floor(k*_gen) is >= 0.5 and at N = ceil(k*_gen) is < 0.5 (the old 1 + 1/O_gen would put
          N = 17 below 0.5); measured recall within 3 SE of Phi(SNR) at >= 6 of the 7 values N = 15..21.
  r = 58, 60: seed-mean recall >= 0.5 at N = floor(k*_gen) and < 0.5 at N = ceil(k*_gen); the per-seed
          crossing lies between those two integers. (The Phi(SNR) curve is NOT tested here: the
          normal approximation is known to be poor.)
  C = 4 at r = 56 (N = 12, 16, 20, 24): seed-mean recall within 2 SE of the C = 1 value at the same N.

Run from backend/:  python -m core.experiments.e10_collapse_grid
Quick check:        python -m core.experiments.e10_collapse_grid --seeds 2
"""
import argparse
import csv
import sys
import time
from math import comb, erf, sqrt, floor, ceil
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import sparse_weight  # noqa: E402
from core.experiments.e01_exact_overlap import activation  # noqa: E402
from capacity_experiment import run_single_trial  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM = 1024
NUM_LOCATIONS = 1000
CROSS_COHESION = 0.05
GRID_C1 = {56: tuple(range(12, 25)), 58: tuple(range(1, 11)), 60: tuple(range(1, 7))}
GRID_C4 = {56: (12, 16, 20, 24)}
SNR_POINTS = tuple(range(15, 22))


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def hyper_pmf(k, population, w):
    return comb(w, k) * comb(population - w, w - k) / comb(population, w)


def predictions(w, r):
    """O_gen, p_r, q_eff, k*_gen and the Phi(SNR) function for the cohesion-0 generator."""
    o_gen = 0.0
    for k in range(0, w + 1):
        pk = hyper_pmf(k, N_DIM - w, w)
        if pk < 1e-15:
            continue
        _, _, o = activation(N_DIM, w, w, w, k, r)
        o_gen += pk * (o or 0.0)
    p_x, _, _ = activation(N_DIM, w, w, w, 0, r)  # marginal activation probability
    q = w / (N_DIM - w)
    h = NUM_LOCATIONS * p_x
    k_star = 1 + 1 / (o_gen * (1 - 2 * q))

    def snr_recall(n_items):
        mean = h * (1 - (n_items - 1) * o_gen * (1 - 2 * q))
        var = (n_items - 1) * (h * o_gen * (1 - o_gen) + 4 * q * (1 - q) * h * h * o_gen * o_gen)
        return phi(mean / sqrt(var)) if var > 0 else 1.0

    return o_gen, p_x, q, k_star, snr_recall


def crossing(points, threshold=0.5):
    pts = sorted(points)
    for (n0, y0), (n1, y1) in zip(pts, pts[1:]):
        if y0 >= threshold > y1:
            return n0 + (y0 - threshold) / (y0 - y1) * (n1 - n0)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    w = sparse_weight(N_DIM, 0.03)

    print(f"Predictions (n={N_DIM}, w={w}, L={NUM_LOCATIONS}), cohesion-0 generator:")
    pred = {}
    for r in GRID_C1:
        o_gen, p_x, q, k_star, f = predictions(w, r)
        pred[r] = (k_star, f)
        print(f"  r={r}: O_gen={o_gen:.4f} p_r={p_x:.4f} q_eff={q:.4f} k*_gen={k_star:.2f} "
              f"(old 1+1/O_gen = {1 + 1 / o_gen:.2f}); Phi(SNR) recall at N="
              f"{floor(k_star)}: {f(floor(k_star)):.3f}, N={ceil(k_star)}: {f(ceil(k_star)):.3f}")
    print("  Phi(SNR) recall at r=56, N=15..21: " +
          " ".join(f"{n}:{pred[56][1](n):.3f}" for n in SNR_POINTS))

    configs = [(N, 1, r) for r, g in GRID_C1.items() for N in g] + \
              [(N, 4, r) for r, g in GRID_C4.items() for N in g]
    print(f"\n{len(configs)} configs x {args.seeds} seeds")
    csv_path = get_csv_output_path("collapse_grid", "e10")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "pooled_N", "num_clusters", "r", "mean_active_recall"])
        for seed in range(args.seeds):
            for N, C, r in configs:
                rng = np.random.default_rng([seed, N, C, r])
                results, _ = run_single_trial(N_DIM, NUM_LOCATIONS, N, 0.0, r, C, CROSS_COHESION, rng)
                rec = float(np.mean([x["active_bit_recall"] for x in results]))
                writer.writerow([seed, N, C, r, round(rec, 4)])
                rows.append((seed, N, C, r, rec))
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)")
    seconds = time.perf_counter() - start

    def stat(N, C, r):
        v = [x[4] for x in rows if x[1] == N and x[2] == C and x[3] == r]
        return float(np.mean(v)), (float(np.std(v, ddof=1) / sqrt(len(v))) if len(v) > 1 else 0.0)

    print("\nCrossing of mean recall at 0.5 per seed (C=1), mean +- sd, against k*_gen:")
    verdict = {}
    for r, grid in GRID_C1.items():
        cs = []
        for seed in range(args.seeds):
            pts = [(x[1], x[4]) for x in rows if x[0] == seed and x[2] == 1 and x[3] == r]
            c = crossing(pts)
            if c is not None:
                cs.append(c)
        k_star = pred[r][0]
        lo, hi = floor(k_star), ceil(k_star)
        m_lo, _ = stat(lo, 1, r)
        m_hi, _ = stat(hi, 1, r)
        mc = float(np.mean(cs)) if cs else None
        sd = float(np.std(cs, ddof=1)) if len(cs) > 1 else 0.0
        if r == 56:
            ok_cross = mc is not None and abs(mc - k_star) <= 0.4
        else:
            ok_cross = mc is not None and lo <= mc <= hi
        ok_int = m_lo >= 0.5 > m_hi
        verdict[r] = (ok_cross, ok_int)
        print(f"  r={r}: crossing {mc if mc is None else round(mc, 2)} +- {sd:.2f} ({len(cs)}/{args.seeds} seeds), "
              f"k*_gen = {k_star:.2f}; recall at N={lo}: {m_lo:.3f}, at N={hi}: {m_hi:.3f}  "
              f"-> crossing criterion {'PASS' if ok_cross else 'MISS'}, integer criterion {'PASS' if ok_int else 'MISS'}")

    print("\nSeed-mean recall vs Phi(SNR), r=56 (C=1):")
    hits = 0
    for n in SNR_POINTS:
        m, se = stat(n, 1, 56)
        p = pred[56][1](n)
        z = (m - p) / se if se > 0 else float("inf")
        hits += abs(z) <= 3
        print(f"  N={n}: measured {m:.3f} +- {se:.3f}, predicted {p:.3f}, z = {z:+.2f}")
    print(f"  within 3 SE at {hits} of {len(SNR_POINTS)} points (criterion: at least 6)")

    print("\nC=4 vs C=1 at r=56 (seed-mean recall, difference in SE):")
    for n in GRID_C4[56]:
        a, sa = stat(n, 1, 56)
        b, sb = stat(n, 4, 56)
        z = (b - a) / sqrt(sa * sa + sb * sb) if (sa + sb) > 0 else 0.0
        print(f"  N={n}: C=1 {a:.3f} +- {sa:.3f}, C=4 {b:.3f} +- {sb:.3f}, z = {z:+.2f}")

    write_manifest(csv_path, "e10_collapse_grid", {
        "vector_dim": N_DIM, "num_locations": NUM_LOCATIONS, "grid_C1": {str(k): list(v) for k, v in GRID_C1.items()},
        "grid_C4": {str(k): list(v) for k, v in GRID_C4.items()}, "cohesion": 0.0, "cross_cohesion": CROSS_COHESION,
        "seeds": args.seeds, "collapse_criterion": "mean active-bit recall crosses 0.5, linear interpolation",
        "enforce_min_activation": False, "address_weight": w, "pattern_weight": w,
        "k_star_gen": {str(r): round(pred[r][0], 3) for r in pred},
    }, seconds)
    print(f"\nResults: {csv_path}")


if __name__ == "__main__":
    main()
