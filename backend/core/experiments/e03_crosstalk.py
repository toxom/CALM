"""E-03: per-location crosstalk of a stored item against the theorem.

The §4.2 quantity is the crosstalk load per activated location: for a stored item
x, the number of OTHER items also written at a location activated by x. Given the
activation set A_x, every location is active for y with probability O(n11)
(addresses are iid), so for one pair E|A_x & A_y| / |A_x| = E[O(n11)] exactly.

One cluster of k_c items is written into a seeded SDM. The generator gives two
members s = round(gamma w) bits shared with the reference and w - s bits from the
n - w positions outside it, so n11 = a + b with a ~ Hypergeometric(w, s, s) and
b ~ Hypergeometric(n - w, w - s, w - s). Three predictions of the load C
(multiplied by k_c - 1 other items):
  (d) exact       E over the n11 distribution of O(n11, r)
  (b) gamma_pair  O at the expected nominal n11 = round(w (g^2 + (1-g)^2 w/(n-w)))
  (c) mean-field  O at n11 = round(gamma w)
Shared locations per pair are predicted exactly as L * E[p_both(n11)].

The load is read from the engine's own per-location write counter
(access_counts), no engine change. The activation sets are recomputed outside the
engine and checked against that counter.

Tolerance (fixed before the run): C within 2 standard errors (over seeds) of (d) in
at least 8 of 9 cells and within 3 in all 9; C above (b) and below (c) in all 9
cells; shared locations per pair within 2 standard errors of (d) in at least 8 of 9.

Run from backend/:  python -m core.experiments.e03_crosstalk
Quick check:        python -m core.experiments.e03_crosstalk --seeds 3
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

from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.cluster_utils import generate_clustered_patterns  # noqa: E402
from core.experiments.e01_exact_overlap import activation  # noqa: E402
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM = 1024
NUM_LOCATIONS = 1000
GAMMAS = (0.5, 0.7, 0.9)
R_VALUES = (56, 58, 60)
K_C = 8

_cache = {}


def act(w, n11, r):
    key = (w, n11, r)
    if key not in _cache:
        _cache[key] = activation(N_DIM, w, w, w, n11, r)
    return _cache[key]


def hyp(pop, succ, draws, a):
    return comb(succ, a) * comb(pop - succ, draws - a) / comb(pop, draws)


def n11_distribution(gamma, w):
    s = round(gamma * w)
    out = {}
    for a in range(0, s + 1):
        pa = hyp(w, s, s, a)
        m = w - s
        for b in range(0, m + 1):
            out[a + b] = out.get(a + b, 0.0) + pa * hyp(N_DIM - w, m, m, b)
    return out


def predictions(gamma, r, w):
    dist = n11_distribution(gamma, w)
    o_d = sum(p * act(w, n11, r)[2] for n11, p in dist.items())
    shared_d = NUM_LOCATIONS * sum(p * act(w, n11, r)[1] for n11, p in dist.items())
    n_b = int(round(w * (gamma ** 2 + (1 - gamma) ** 2 * w / (N_DIM - w))))
    o_b = act(w, n_b, r)[2]
    o_c = act(w, int(round(gamma * w)), r)[2]
    return {"O_exact": o_d, "O_pair": o_b, "O_meanfield": o_c, "shared_exact": shared_d,
            "load_exact": (K_C - 1) * o_d, "load_pair": (K_C - 1) * o_b,
            "load_meanfield": (K_C - 1) * o_c, "activated": NUM_LOCATIONS * act(w, 0, r)[0]}


def one_trial(gamma, r, rng):
    w = sparse_weight(N_DIM, 0.03)
    sdm = SparseDistributedMemory(
        vector_dim=N_DIM, num_locations=NUM_LOCATIONS, access_radius=r,
        enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)),
    )
    _, members = generate_clustered_patterns(N_DIM, w, gamma, K_C, rng=rng)
    masks = []
    for m in members:
        dist = np.sum(sdm.addresses != m, axis=1)
        mask = dist <= r
        n_engine = sdm.write(m)
        assert n_engine == int(mask.sum()), "activation set differs from the engine's write"
        masks.append(mask)
    masks = np.array(masks)                      # (k_c, L)
    assert np.array_equal(sdm.access_counts, masks.sum(axis=0)), "per-location counter differs"
    writes = sdm.access_counts                   # items written per location (engine counter)

    loads, shared, any_share, sizes = [], [], [], []
    for i in range(K_C):
        a_x = masks[i]
        if not a_x.any():
            continue
        loads.append(float(np.mean(writes[a_x] - 1)))
        sizes.append(int(a_x.sum()))
        for j in range(K_C):
            if j != i:
                s = int(np.sum(a_x & masks[j]))
                shared.append(s)
        others = [int(np.sum(a_x & masks[j])) for j in range(K_C) if j != i]
        any_share.append(float(np.mean([o > 0 for o in others])))
    return (float(np.mean(loads)), float(np.mean(shared)), float(np.mean(any_share)),
            float(np.mean(sizes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    w = sparse_weight(N_DIM, 0.03)

    preds = {(g, r): predictions(g, r, w) for g in GAMMAS for r in R_VALUES}
    print(f"Predictions (n={N_DIM}, w={w}, L={NUM_LOCATIONS}, k_c={K_C}); load = crosstalk per activated location:")
    print("  gamma  r   load(d exact)  load(b pair)  load(c mean-field)  shared/pair(d)  activated")
    for (g, r), p in preds.items():
        print(f"  {g:<5} {r}   {p['load_exact']:>10.3f} {p['load_pair']:>13.3f} {p['load_meanfield']:>17.3f}"
              f" {p['shared_exact']:>15.2f} {p['activated']:>10.1f}")

    csv_path = get_csv_output_path("crosstalk", "e03")
    rows = []
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "gamma", "r", "load", "shared_per_pair", "frac_items_sharing", "activated"])
        for seed in range(args.seeds):
            for g in GAMMAS:
                for r in R_VALUES:
                    rng = np.random.default_rng([seed, int(round(g * 100)), r])
                    load, shared, frac, size = one_trial(g, r, rng)
                    rows.append((seed, g, r, load, shared, frac, size))
                    writer.writerow([seed, g, r, round(load, 5), round(shared, 4), round(frac, 4), round(size, 2)])
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)")
    seconds = time.perf_counter() - start

    def stats(g, r, col):
        v = np.array([row[col] for row in rows if row[1] == g and row[2] == r])
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))

    print("\nMeasured vs predicted (mean +- standard error over seeds; z = (measured - exact) / SE):")
    print("  gamma  r   load measured     (d) exact   z     (b) pair  (c) mean-field | shared/pair measured  (d)   z | items sharing >=1")
    ok_load2 = ok_load3 = ok_sh2 = ok_b = ok_c = 0
    for g in GAMMAS:
        for r in R_VALUES:
            p = preds[(g, r)]
            m, se = stats(g, r, 3)
            sh, se_sh = stats(g, r, 4)
            fr, _ = stats(g, r, 5)
            z = (m - p["load_exact"]) / se if se else float("inf")
            z_sh = (sh - p["shared_exact"]) / se_sh if se_sh else float("inf")
            ok_load2 += abs(z) <= 2
            ok_load3 += abs(z) <= 3
            ok_sh2 += abs(z_sh) <= 2
            ok_b += m > p["load_pair"]
            ok_c += m < p["load_meanfield"]
            print(f"  {g:<5} {r}   {m:>7.3f}+-{se:.3f}  {p['load_exact']:>9.3f} {z:>+6.2f} {p['load_pair']:>9.3f} {p['load_meanfield']:>11.3f}"
                  f" | {sh:>8.2f}+-{se_sh:.2f} {p['shared_exact']:>8.2f} {z_sh:>+6.2f} | {fr:.3f}")
    print(f"\nTolerance: load within 2 SE of (d) in {ok_load2}/9 cells (need >= 8), within 3 SE in {ok_load3}/9 (need 9);"
          f" above (b) in {ok_b}/9 (need 9); below (c) in {ok_c}/9 (need 9); shared/pair within 2 SE in {ok_sh2}/9 (need >= 8).")

    write_manifest(csv_path, "e03_crosstalk", {
        "vector_dim": N_DIM, "num_locations": NUM_LOCATIONS, "gammas": GAMMAS, "r_values": R_VALUES,
        "k_c": K_C, "seeds": args.seeds, "enforce_min_activation": False,
        "address_weight": w, "pattern_weight": w,
        "predictions": {f"{g}_{r}": {k: round(v, 4) for k, v in p.items()} for (g, r), p in preds.items()},
        "tolerance": "load within 2 SE of exact in >=8/9 and 3 SE in 9/9; above pair and below mean-field in 9/9",
    }, seconds)


if __name__ == "__main__":
    main()
