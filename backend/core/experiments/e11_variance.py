"""E-11: variance of the per-bit accumulator (I-47).

Reading x with the unweighted sum, bit j of the output is [S_j > 0] with
S_j = sum of the counters (+1 for a stored 1, -1 for a stored 0) over the H
locations activated by x. Writing m_i = |A_x & A_i| for another item i,
  S_j = (+-H for x's own write) + sum_i s_ij m_i,
where s_ij = +1 if bit j of item i is 1. For a pair with overlap n11 (the E-03
generator law), m_i | n11 ~ Binomial(H, O(n11)) and, for a bit j that x has set,
s_ij = +1 with probability n11 / w; for a bit x has clear, with probability
(w - n11) / (n - w). Items are taken as independent, so
  mean S = +-H + (k_c - 1) E[c],   Var S = (k_c - 1) (E[c^2] - E[c]^2),
  c = s m,  E[c | n11] = H O (2p - 1),  E[c^2 | n11] = H O (1 - O) + (H O)^2.
Predicted bit recall = Phi(mean / sd). H is the realised |A_x| of each item.
Iteration 1 pooled all bits x has set and gave a variance about 3 to 4 times too small:
the bits are of two types (section 4.4). A bit x shares with the reference (an
aggregate bit, s = round(gamma w) of them) is set in another item with probability
s / w = gamma; a bit x has set outside the reference (a distinguishing bit) with
probability (w - s) / (n - w). Pooling the two mixes two different means. Iteration 2
conditions on the bit type, which is the paper's Sigma_agg / Sigma_dist split, and
treats the signs and the overlaps as independent given the type. Predicted:
  mean S = H + (k_c - 1) H E[O] (2p - 1),  Var S = (k_c - 1)(E[H O (1 - O) + (H O)^2] - (H E[O] (2p - 1))^2).

Run from backend/:  python -m core.experiments.e11_variance
Quick check:        python -m core.experiments.e11_variance --seeds 3
"""
import argparse
import csv
import sys
import time
from math import erf, sqrt
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.cluster_utils import generate_clustered_patterns  # noqa: E402
from core.experiments.e03_crosstalk import n11_distribution, act  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM, L, K_C = 1024, 1000, 8
GAMMAS = (0.5, 0.7, 0.9)
R_VALUES = (56, 58, 60)


def phi(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def model(gamma, r, w, H, k_c):
    """mean and sd of S_j for the two bit types x has set, given H."""
    dist = n11_distribution(gamma, w)
    sh = round(gamma * w)
    pr = {"agg": sh / w, "dist": (w - sh) / (N_DIM - w)}
    eO = sum(p * act(w, n11, r)[2] for n11, p in dist.items())
    e2 = sum(p * (H * act(w, n11, r)[2] * (1 - act(w, n11, r)[2]) + (H * act(w, n11, r)[2]) ** 2)
             for n11, p in dist.items())
    out = {}
    for cls, p in pr.items():
        e1 = H * eO * (2 * p - 1)
        out[cls] = (H + (k_c - 1) * e1, sqrt((k_c - 1) * (e2 - e1 ** 2)))
    return out


def one_trial(gamma, r, rng):
    w = sparse_weight(N_DIM, 0.03)
    sdm = SparseDistributedMemory(vector_dim=N_DIM, num_locations=L, access_radius=r,
                                  enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)))
    ref, members = generate_clustered_patterns(N_DIM, w, gamma, K_C, rng=rng)
    for m in members:
        sdm.write(m)
    res = {"agg": [], "dist": []}
    for x in members:
        a_x = np.sum(sdm.addresses != x, axis=1) <= r
        H = int(a_x.sum())
        if H == 0:
            continue
        S = sdm.memory[a_x].sum(axis=0)
        out, _ = sdm.read(x, weighted=False)
        assert np.array_equal(out[S != 0], (S[S != 0] > 0).astype(int)), "read differs from the sum"  # ties are float round-off
        md = model(gamma, r, w, H, K_C)
        for cls, mask in (("agg", (x == 1) & (ref == 1)), ("dist", (x == 1) & (ref == 0))):
            if not mask.any():
                continue
            mu, sd = md[cls]
            z = (S[mask] - mu) / sd
            res[cls].append((z, float(np.mean(S[mask] > 0)), phi(mu / sd), H))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()
    w = sparse_weight(N_DIM, 0.03)
    print(f"Predictions (n={N_DIM}, w={w}, L={L}, k_c={K_C}), nominal H = L * p_r:")
    print("  gamma r   H   agg: mean  sd  Phi(mean/sd) | dist: mean  sd  Phi(mean/sd)")
    for g in GAMMAS:
        for r in R_VALUES:
            H = int(round(L * act(w, 0, r)[0]))
            md = model(g, r, w, H, K_C)
            (m1, s1), (m0, s0) = md["agg"], md["dist"]
            print(f"  {g:<5} {r} {H:>4}   {m1:>9.2f} {s1:>7.2f} {phi(m1 / s1):>7.3f}      {m0:>9.2f} {s0:>7.2f} {phi(m0 / s0):>7.3f}")
    if args.predict_only:
        return
    path = get_csv_output_path("variance", "e11")
    data = {}
    t0 = time.perf_counter()
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seed", "gamma", "r", "cls", "items", "mean_H", "mean_z", "mean_z2", "recall", "pred_recall"])
        for seed in range(args.seeds):
            for g in GAMMAS:
                for r in R_VALUES:
                    res = one_trial(g, r, np.random.default_rng([seed, int(round(g * 100)), r]))
                    for cls, lst in res.items():
                        if not lst:
                            continue
                        zz = np.concatenate([z for z, _, _, _ in lst])
                        row = (float(zz.mean()), float(np.mean(zz ** 2)), float(np.mean([rc for _, rc, _, _ in lst])),
                               float(np.mean([pr for _, _, pr, _ in lst])))
                        data.setdefault((g, r, cls), []).append(row)
                        wr.writerow([seed, g, r, cls, len(lst), round(np.mean([h for _, _, _, h in lst]), 2)] + [round(v, 4) for v in row])
            print(f"  seed {seed + 1}/{args.seeds} ({time.perf_counter() - t0:.0f}s)")
    sec = time.perf_counter() - t0

    def se(v):
        v = np.asarray(v, float)
        return float(v.std(ddof=1) / sqrt(len(v)))

    print("\nz = (S - mean) / sd per bit, pooled over a seed's items and bits; E[z^2] should be 1.")
    print("  gamma r  type   mean z (SE)      E[z^2] (SE)      recall meas   pred   diff")
    ok_v = ok_m = ok5 = ok10 = tot = 0
    for g in GAMMAS:
        for r in R_VALUES:
            for cls in ("agg", "dist"):
                d = np.array(data[(g, r, cls)])
                mz, vz, rc, pr = d[:, 0].mean(), d[:, 1].mean(), d[:, 2].mean(), d[:, 3].mean()
                tot += 1
                ok_v += abs(vz - 1.0) <= max(0.25, 2 * se(d[:, 1]))
                ok_m += abs(mz) <= max(0.25, 2 * se(d[:, 0]))
                ok5 += abs(rc - pr) <= 0.05
                ok10 += abs(rc - pr) <= 0.10
                print(f"  {g:<5} {r}  {cls:<5} {mz:>+7.3f} ({se(d[:, 0]):.3f})  {vz:>7.3f} ({se(d[:, 1]):.3f})   {rc:>7.3f}     {pr:>7.3f} {rc - pr:>+7.3f}")
    print(f"\nTolerance (of {tot} type-cells): E[z^2] within 0.25 of 1 (or 2 SE) in {ok_v} (need >= 14); |mean z| within 0.25 (or 2 SE) in {ok_m} (need >= 14);"
          f" recall within 0.05 of prediction in {ok5} (need >= 12), within 0.10 in {ok10} (need >= 16).")
    write_manifest(path, "e11_variance", {"vector_dim": N_DIM, "num_locations": L, "k_c": K_C, "gammas": GAMMAS,
                                          "r_values": R_VALUES, "seeds": args.seeds, "enforce_min_activation": False,
                                          "read": "weighted=False", "iteration": 2}, sec)


if __name__ == "__main__":
    main()
