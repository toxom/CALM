"""E-12: E-11 with other clusters (the M term of section 4.4).

C clusters of k_c items each. Cluster 1's reference is drawn fresh; each other cluster's
reference shares round(0.05 w) bits with it (the engine experiments' star layout, cross
cohesion 0.05). For an item x, M = (C - 1) k_c items lie in other clusters. The bit
types of x are the two bulk types of E-11, restricted to bits that lie in no other
cluster's reference (nearly all bits):
  agg  : x_j = 1, j in x's own reference,       p_in = gamma, p_x = (w - s) / (n - w)
  dist : x_j = 1, j not in x's own reference,   p_in = (w - s) / (n - w), p_x = (w - s) / (n - w)
with s = round(gamma w); p_in is the chance that an item of x's own cluster has bit j, p_x
the chance for an item of another cluster (j is then outside that cluster's reference).
Model (items independent given the type, signs independent of overlaps given the type):
  mean S = H [1 + (k_c - 1) Ob_in (2 p_in - 1) + M Ob_x (2 p_x - 1)]
  Var S  = (k_c - 1) (E_in[c2] - (H Ob_in (2 p_in - 1))^2) + M (E_x[c2] - (H Ob_x (2 p_x - 1))^2)
  c2 = H O (1 - O) + (H O)^2, expectations over the pair overlap n11.
The within-cluster n11 law is the E-03 hypergeometric law. The cross-cluster law has no
closed form here, so it is sampled from the generator alone (4000 pairs per gamma, no
engine, seed 12345). Also reported: the prediction with the M term left out, to show
whether the M term changes the answer.
Run from backend/:  python -m core.experiments.e12_other_clusters
"""
import argparse
import csv
import sys
import time
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.cluster_utils import generate_clustered_patterns, generate_reference_pattern  # noqa: E402
from core.experiments.e03_crosstalk import n11_distribution, act  # noqa: E402
from core.experiments.e11_variance import phi  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM, L, K_C = 1024, 1000, 4
CROSS = 0.05
GAMMAS = (0.5, 0.7, 0.9)
R_VALUES = (56, 58)
C_VALUES = (2, 4)
_cross_cache = {}


def build(gamma, n_clusters, w, rng):
    ref1 = generate_reference_pattern(N_DIM, w, rng)
    refs, items, cl = [ref1], [], []
    _, mem = generate_clustered_patterns(N_DIM, w, gamma, K_C, reference=ref1, rng=rng)
    items += mem
    cl += [0] * K_C
    for c in range(1, n_clusters):
        _, (ref_c,) = generate_clustered_patterns(N_DIM, w, CROSS, 1, reference=ref1, rng=rng)
        refs.append(ref_c)
        _, mem = generate_clustered_patterns(N_DIM, w, gamma, K_C, reference=ref_c, rng=rng)
        items += mem
        cl += [c] * K_C
    return refs, items, cl


def cross_distribution(gamma, w):
    if gamma not in _cross_cache:
        rng = np.random.default_rng(12345)
        cnt = Counter()
        T = 4000
        for _ in range(T):
            ref1 = generate_reference_pattern(N_DIM, w, rng)
            _, (x,) = generate_clustered_patterns(N_DIM, w, gamma, 1, reference=ref1, rng=rng)
            _, (ref_b,) = generate_clustered_patterns(N_DIM, w, CROSS, 1, reference=ref1, rng=rng)
            _, (y,) = generate_clustered_patterns(N_DIM, w, gamma, 1, reference=ref_b, rng=rng)
            cnt[int(np.sum(x & y))] += 1
        _cross_cache[gamma] = {k: v / T for k, v in cnt.items()}
    return _cross_cache[gamma]


def moments(dist, w, r, H):
    eO = sum(p * act(w, k, r)[2] for k, p in dist.items())
    e2 = sum(p * (H * act(w, k, r)[2] * (1 - act(w, k, r)[2]) + (H * act(w, k, r)[2]) ** 2) for k, p in dist.items())
    return eO, e2


def model(gamma, r, w, H, n_clusters, with_m=True):
    s = round(gamma * w)
    qx = (w - s) / (N_DIM - w)
    M = (n_clusters - 1) * K_C if with_m else 0
    eO_in, e2_in = moments(n11_distribution(gamma, w), w, r, H)
    eO_x, e2_x = moments(cross_distribution(gamma, w), w, r, H)
    out = {}
    for cls, p_in in (("agg", s / w), ("dist", qx)):
        m_in = H * eO_in * (2 * p_in - 1)
        m_x = H * eO_x * (2 * qx - 1)
        mean = H + (K_C - 1) * m_in + M * m_x
        var = (K_C - 1) * (e2_in - m_in ** 2) + M * (e2_x - m_x ** 2)
        out[cls] = (mean, sqrt(var))
    return out


def one_trial(gamma, r, n_clusters, rng):
    w = sparse_weight(N_DIM, 0.03)
    sdm = SparseDistributedMemory(vector_dim=N_DIM, num_locations=L, access_radius=r,
                                  enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)))
    refs, items, cl = build(gamma, n_clusters, w, rng)
    for m in items:
        sdm.write(m)
    res = {"agg": [], "dist": []}
    for x, c in zip(items, cl):
        a_x = np.sum(sdm.addresses != x, axis=1) <= r
        H = int(a_x.sum())
        if H == 0:
            continue
        S = sdm.memory[a_x].sum(axis=0)
        out, _ = sdm.read(x, weighted=False)
        assert np.array_equal(out[S != 0], (S[S != 0] > 0).astype(int)), "read differs from the sum"
        other = np.zeros(N_DIM, dtype=bool)
        for d, ref in enumerate(refs):
            if d != c:
                other |= ref == 1
        own = refs[c] == 1
        md = model(gamma, r, w, H, n_clusters)
        m0 = model(gamma, r, w, H, n_clusters, with_m=False)
        for cls, mask in (("agg", (x == 1) & own & ~other), ("dist", (x == 1) & ~own & ~other)):
            if not mask.any():
                continue
            mu, sd = md[cls]
            z = (S[mask] - mu) / sd
            res[cls].append((z, float(np.mean(S[mask] > 0)), phi(mu / sd), phi(m0[cls][0] / m0[cls][1]), H))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()
    w = sparse_weight(N_DIM, 0.03)
    print(f"Predictions (n={N_DIM}, w={w}, L={L}, k_c={K_C}, cross cohesion {CROSS}); nominal H = L p_r.")
    print("  gamma r  C   H |  agg: mean   sd  Phi  (Phi without M) | dist: mean   sd   Phi (Phi without M)")
    for g in GAMMAS:
        for r in R_VALUES:
            for C in C_VALUES:
                H = int(round(L * act(w, 0, r)[0]))
                md, m0 = model(g, r, w, H, C), model(g, r, w, H, C, with_m=False)
                a, d = md["agg"], md["dist"]
                print(f"  {g:<5} {r} {C} {H:>4} | {a[0]:>9.1f} {a[1]:>7.1f} {phi(a[0] / a[1]):>6.3f} ({phi(m0['agg'][0] / m0['agg'][1]):.3f})"
                      f" | {d[0]:>9.1f} {d[1]:>7.1f} {phi(d[0] / d[1]):>6.3f} ({phi(m0['dist'][0] / m0['dist'][1]):.3f})")
    if args.predict_only:
        return
    path = get_csv_output_path("variance", "e12")
    data = {}
    t0 = time.perf_counter()
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seed", "gamma", "r", "clusters", "cls", "items", "mean_H", "mean_z", "mean_z2", "recall", "pred_recall", "pred_recall_no_M"])
        for seed in range(args.seeds):
            for g in GAMMAS:
                for r in R_VALUES:
                    for C in C_VALUES:
                        res = one_trial(g, r, C, np.random.default_rng([seed, int(round(g * 100)), r, C]))
                        for cls, lst in res.items():
                            if not lst:
                                continue
                            zz = np.concatenate([z for z, *_ in lst])
                            row = (float(zz.mean()), float(np.mean(zz ** 2)), float(np.mean([t[1] for t in lst])),
                                   float(np.mean([t[2] for t in lst])), float(np.mean([t[3] for t in lst])))
                            data.setdefault((g, r, C, cls), []).append(row)
                            wr.writerow([seed, g, r, C, cls, len(lst), round(np.mean([t[4] for t in lst]), 2)] + [round(v, 4) for v in row])
            print(f"  seed {seed + 1}/{args.seeds} ({time.perf_counter() - t0:.0f}s)")
    sec = time.perf_counter() - t0

    def se(v):
        v = np.asarray(v, float)
        return float(v.std(ddof=1) / sqrt(len(v)))

    print("\n  gamma r  C type   mean z (SE)    E[z^2] (SE)    recall meas  pred   diff  | pred without M  diff")
    ok_v = ok_m = ok5 = ok10 = tot = noM_bad = 0
    ok_v_agg = tot_agg = 0
    for g in GAMMAS:
        for r in R_VALUES:
            for C in C_VALUES:
                for cls in ("agg", "dist"):
                    d = np.array(data[(g, r, C, cls)])
                    mz, vz, rc, pr, p0 = d[:, 0].mean(), d[:, 1].mean(), d[:, 2].mean(), d[:, 3].mean(), d[:, 4].mean()
                    tot += 1
                    okv = abs(vz - 1.0) <= max(0.25, 2 * se(d[:, 1]))
                    ok_v += okv
                    if cls == "agg":
                        tot_agg += 1
                        ok_v_agg += okv
                    ok_m += abs(mz) <= max(0.25, 2 * se(d[:, 0]))
                    ok5 += abs(rc - pr) <= 0.05
                    ok10 += abs(rc - pr) <= 0.10
                    noM_bad += abs(rc - p0) > 0.10
                    print(f"  {g:<5} {r} {C} {cls:<5} {mz:>+7.3f} ({se(d[:, 0]):.3f}) {vz:>7.3f} ({se(d[:, 1]):.3f})  {rc:>7.3f}   {pr:>7.3f} {rc - pr:>+7.3f} | {p0:>7.3f} {rc - p0:>+7.3f}")
    print(f"\nTolerance (of {tot} type-cells): E[z^2] within 0.25 of 1 (or 2 SE) in {ok_v} (need >= 18), aggregate cells {ok_v_agg}/{tot_agg} (need >= 10);"
          f" |mean z| within 0.25 (or 2 SE) in {ok_m} (need >= 20); recall within 0.05 of prediction in {ok5} (need >= 18), within 0.10 in {ok10} (need >= 22)."
          f" Cells where leaving out M misses by more than 0.10: {noM_bad}.")
    write_manifest(path, "e12_other_clusters", {"vector_dim": N_DIM, "num_locations": L, "k_c": K_C, "gammas": GAMMAS,
                   "r_values": R_VALUES, "cluster_counts": C_VALUES, "cross_cohesion": CROSS, "seeds": args.seeds,
                   "enforce_min_activation": False, "read": "weighted=False"}, sec)


if __name__ == "__main__":
    main()
