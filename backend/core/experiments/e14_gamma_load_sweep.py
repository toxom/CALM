"""E-14 (I-43): recall against cohesion gamma_c and load N, one and four clusters, with spread.

Section 4.3 of the paper reported two cohesion values (0 and 0.9), one load, 8 trials and no
spread. This sweeps gamma_c in {0, 0.3, 0.5, 0.7, 0.9} and N = 20 to 48 items at r = 56,
for 1 cluster (k_c = N) and 4 clusters (k_c = N / 4, cross cohesion 0.05), mean and sd over
seeds. R_agg = recall over all active bits of the item, R_proto over its bits shared with
its cluster reference, R_dist over the others (as in E-06).

Prediction (written to the tracker before the run): the per-bit-type accumulator model of
E-11 / E-12 with k_c and M = (C - 1) k_c generalised,
  R_proto = E_H Phi(mu_agg / sd_agg),  R_dist = E_H Phi(mu_dist / sd_dist),
  R_agg   = (s R_proto + (w - s) R_dist) / w,
H ~ Binomial(L, p_r), recall 0 for H = 0. The model is for the unweighted sum; the engine's
default read is also used, and both are reported.

Run from backend/:  python -m core.experiments.e14_gamma_load_sweep
Predictions only:   python -m core.experiments.e14_gamma_load_sweep --predict-only
"""
import argparse
import csv
import sys
import time
from math import comb, sqrt
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.cluster_utils import generate_clustered_patterns, generate_reference_pattern  # noqa: E402
from core.experiments.e03_crosstalk import n11_distribution, act  # noqa: E402
from core.experiments.e11_variance import phi  # noqa: E402
from core.experiments.e12_other_clusters import cross_distribution, CROSS  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM, L = 1024, 1000
GAMMAS = (0.0, 0.3, 0.5, 0.7, 0.9)
R = 56
N_VALUES = (20, 24, 28, 32, 36, 40, 44, 48)
C_VALUES = (1, 4)
_mom = {}


def law_moments(dist, w, r):
    """E[O], E[O(1-O)], E[O^2] over the n11 law."""
    a1 = sum(p * act(w, k, r)[2] for k, p in dist.items())
    a2 = sum(p * act(w, k, r)[2] * (1 - act(w, k, r)[2]) for k, p in dist.items())
    a3 = sum(p * act(w, k, r)[2] ** 2 for k, p in dist.items())
    return a1, a2, a3


def moments_for(gamma, w, r, with_cross):
    key = (gamma, w, r, with_cross)
    if key not in _mom:
        _mom[key] = (law_moments(n11_distribution(gamma, w), w, r),
                     law_moments(cross_distribution(gamma, w), w, r) if with_cross else None)
    return _mom[key]


def binom_pmf(p, n=L):
    lo = max(0, int(n * p - 8 * sqrt(n * p * (1 - p) + 1)))
    hi = min(n, int(n * p + 8 * sqrt(n * p * (1 - p) + 1)) + 1)
    return {h: comb(n, h) * p ** h * (1 - p) ** (n - h) for h in range(lo, hi + 1)}


def predict(gamma, w, r, n_items, n_clusters):
    """Predicted (R_agg, R_proto, R_dist) by the bit-type accumulator model."""
    k_c = n_items // n_clusters
    m_other = (n_clusters - 1) * k_c
    s = round(gamma * w)
    qx = (w - s) / (N_DIM - w)
    (o1, o2, o3), cross = moments_for(gamma, w, r, n_clusters > 1)
    p_r = act(w, 0, r)[0]
    rec = {"agg": 0.0, "dist": 0.0}
    for H, ph in binom_pmf(p_r).items():
        if H == 0:
            continue
        e2_in = H * o2 + H * H * o3
        for cls, p_in in (("agg", s / w), ("dist", qx)):
            m_in = H * o1 * (2 * p_in - 1)
            mean = H + (k_c - 1) * m_in
            var = (k_c - 1) * (e2_in - m_in ** 2)
            if m_other:
                x1, x2, x3 = cross
                m_x = H * x1 * (2 * qx - 1)
                mean += m_other * m_x
                var += m_other * (H * x2 + H * H * x3 - m_x ** 2)
            rec[cls] += ph * phi(mean / sqrt(var)) if var > 0 else ph * (1.0 if mean > 0 else 0.0)
    r_p, r_d = rec["agg"], rec["dist"]
    return (s * r_p + (w - s) * r_d) / w, r_p, r_d


def build(gamma, n_clusters, k_c, w, rng):
    ref1 = generate_reference_pattern(N_DIM, w, rng)
    refs, items, cl = [ref1], [], []
    _, mem = generate_clustered_patterns(N_DIM, w, gamma, k_c, reference=ref1, rng=rng)
    items += mem
    cl += [0] * k_c
    for c in range(1, n_clusters):
        _, (ref_c,) = generate_clustered_patterns(N_DIM, w, CROSS, 1, reference=ref1, rng=rng)
        refs.append(ref_c)
        _, mem = generate_clustered_patterns(N_DIM, w, gamma, k_c, reference=ref_c, rng=rng)
        items += mem
        cl += [c] * k_c
    return refs, items, cl


def one_trial(gamma, r, n_items, n_clusters, rng):
    w = sparse_weight(N_DIM, 0.03)
    k_c = n_items // n_clusters
    sdm = SparseDistributedMemory(vector_dim=N_DIM, num_locations=L, access_radius=r,
                                  enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)))
    refs, items, cl = build(gamma, n_clusters, k_c, w, rng)
    for m in items:
        sdm.write(m)
    agg, agg_sum, proto, dist = [], [], [], []
    for x, c in zip(items, cl):
        out, _ = sdm.read(x)
        a_x = np.sum(sdm.addresses != x, axis=1) <= r
        S = sdm.memory[a_x].sum(axis=0) if a_x.any() else np.zeros(N_DIM)
        pred = np.asarray(out) == 1
        pred_sum = S > 0
        active = x == 1
        own = refs[c] == 1
        agg.append(float(np.sum(active & pred) / active.sum()))
        agg_sum.append(float(np.sum(active & pred_sum) / active.sum()))
        if (active & own).any():
            proto.append(float(np.sum(active & own & pred) / np.sum(active & own)))
        if (active & ~own).any():
            dist.append(float(np.sum(active & ~own & pred) / np.sum(active & ~own)))
    mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return mean(agg), mean(agg_sum), mean(proto), mean(dist)


def fmt(v):
    return "" if v is None else round(v, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    w = sparse_weight(N_DIM, 0.03)
    gammas = (0.0, 0.9) if args.quick else GAMMAS
    n_values = (20, 32, 48) if args.quick else N_VALUES

    pred = {}
    print("Predicted R_agg | R_proto | R_dist, r = 56")
    for C in C_VALUES:
        for g in gammas:
            cells = []
            for n in n_values:
                pred[(g, n, C)] = predict(g, w, R, n, C)
                a, p, d = pred[(g, n, C)]
                cells.append(f"N={n}: {a:.3f}|{p:.3f}|{d:.3f}")
            print(f"  C={C} gamma={g}: " + "  ".join(cells))
    if args.predict_only:
        return

    csv_path = get_csv_output_path("gamma_load", "e14")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "gamma", "N", "C", "R_agg", "R_agg_sum", "R_proto", "R_dist"])
        for seed in range(args.seeds):
            for C in C_VALUES:
                for g in gammas:
                    for n in n_values:
                        rng = np.random.default_rng([14, seed, int(round(g * 100)), R, n, C])
                        a, asum, p, d = one_trial(g, R, n, C, rng)
                        rows.append((seed, g, n, C, a, asum, p, d))
                        writer.writerow([seed, g, n, C, fmt(a), fmt(asum), fmt(p), fmt(d)])
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)", flush=True)
    seconds = time.perf_counter() - start

    def stat(g, n, C, col):
        v = [row[col] for row in rows if row[1] == g and row[2] == n and row[3] == C and row[col] is not None]
        return (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else (None, None)

    print("\nMeasured mean +- sd over seeds (default read) vs predicted; R_agg")
    ok = {"agg": 0, "proto": 0, "dist": 0}
    tot = {"agg": 0, "proto": 0, "dist": 0}
    for C in C_VALUES:
        for g in gammas:
            for n in n_values:
                pa, pp, pd_ = pred[(g, n, C)]
                ma, sa = stat(g, n, C, 4)
                ms, _ = stat(g, n, C, 5)
                mp, _ = stat(g, n, C, 6)
                md, _ = stat(g, n, C, 7)
                print(f"  C={C} gamma={g} N={n}: R_agg {ma:.3f}+-{sa:.3f} (sum {ms:.3f}) vs {pa:.3f}; "
                      f"R_proto {'n/a' if mp is None else f'{mp:.3f}'} vs {pp:.3f}; R_dist {'n/a' if md is None else f'{md:.3f}'} vs {pd_:.3f}")
                for key, m, p in (("agg", ma, pa), ("proto", mp, pp), ("dist", md, pd_)):
                    if m is not None and not (key == "proto" and round(g * w) == 0):
                        tot[key] += 1
                        ok[key] += abs(m - p) <= 0.05
    print("\nCells within 0.05 of the prediction: "
          + ", ".join(f"R_{k} {ok[k]} of {tot[k]}" for k in ok))
    write_manifest(csv_path, "e14_gamma_load_sweep", {
        "vector_dim": N_DIM, "num_locations": L, "r": R, "gammas": gammas, "n_values": n_values,
        "c_values": C_VALUES, "seeds": args.seeds, "cross_cohesion": CROSS, "enforce_min_activation": False,
        "address_weight": w, "pattern_weight": w,
        "predictions": {f"{g}_{n}_{C}": [round(v, 4) for v in pred[(g, n, C)]] for (g, n, C) in pred},
    }, seconds)


if __name__ == "__main__":
    main()
