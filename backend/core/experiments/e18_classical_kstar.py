"""E-18 (I-13, I-59): classical fixed-weight capacity k*(r) and optimal radius r*.

Section 2.3: k* comes from a scalar signal-to-noise ratio at the concentrated pair overlap, and r* is
the radius that maximises k* for fixed n and L. Here k*(r, thr) is the largest number of items N
(one cluster, independent fixed-weight patterns) for which the per-bit recall of the accumulator
model (E-14, C = 1, gamma_c = 0) stays >= thr. Two versions:
  scalar: n_11 fixed at round(w^2/n) (the concentrated overlap of independent patterns);
  exact : the generator's pair law at gamma_c = 0 (E n_11 = w^2/(n - w)).
Thresholds 0.90, 0.95, 0.99. n 1024, w = w_a = 31, L 1000, r 48..62, N up to 200.

Run from backend/:  python -m core.experiments.e18_classical_kstar
"""
import sys
from math import sqrt
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import sparse_weight  # noqa: E402
from core.experiments.e03_crosstalk import n11_distribution, act  # noqa: E402
from core.experiments.e11_variance import phi  # noqa: E402
from core.experiments.e14_gamma_load_sweep import binom_pmf, law_moments, L, N_DIM  # noqa: E402

THRESHOLDS = (0.90, 0.95, 0.99)
RADII = range(48, 63)
N_MAX = 200


def recall(dist, w, r, n_items):
    """Per-bit recall (individuating bits, gamma_c = 0, one cluster) of the accumulator model."""
    o1, o2, o3 = law_moments(dist, w, r)
    p_in = w / (N_DIM - w)
    p_r = act(w, 0, r)[0]
    total = 0.0
    for H, ph in binom_pmf(p_r).items():
        if H == 0:
            continue
        m_in = H * o1 * (2 * p_in - 1)
        mean = H + (n_items - 1) * m_in
        var = (n_items - 1) * (H * o2 + H * H * o3 - m_in ** 2)
        total += ph * (phi(mean / sqrt(var)) if var > 0 else (1.0 if mean > 0 else 0.0))
    return total


def kstar(dist, w, r, thr):
    best = 0
    for n_items in range(1, N_MAX + 1):
        if recall(dist, w, r, n_items) >= thr:
            best = n_items
        elif n_items > best + 3:
            break
    return best


def main():
    w = sparse_weight(N_DIM, 0.03)
    laws = {"scalar": {round(w * w / N_DIM): 1.0}, "exact": n11_distribution(0.0, w)}
    print(f"n = {N_DIM}, w = {w}, L = {L}; scalar n11 = {round(w * w / N_DIM)}")
    res = {}
    for thr in THRESHOLDS:
        print(f"\nthreshold {thr}: k*(r) scalar | exact")
        for r in RADII:
            res[(thr, r)] = {name: kstar(d, w, r, thr) for name, d in laws.items()}
            print(f"  r {r}: {res[(thr, r)]['scalar']:3d} | {res[(thr, r)]['exact']:3d}")
    print("\nOptimal radius r* (first maximiser) and k*(r*):")
    ok = True
    for thr in THRESHOLDS:
        row = {}
        for name in laws:
            rs = max(RADII, key=lambda r: (res[(thr, r)][name], -r))
            row[name] = (rs, res[(thr, rs)][name])
        ds = abs(row["scalar"][0] - row["exact"][0])
        dk = abs(row["scalar"][1] - row["exact"][1]) / max(row["exact"][1], 1)
        interior = all(min(RADII) < row[n][0] < max(RADII) for n in laws)
        ok &= ds <= 1 and dk <= 0.05 and interior
        print(f"  thr {thr}: scalar r* {row['scalar'][0]} k* {row['scalar'][1]} | exact r* {row['exact'][0]} "
              f"k* {row['exact'][1]}; d r* {ds}, d k* {100 * dk:.1f} %, interior {interior}")
    print("\nCriteria (interior maximum; r* within 1; k* within 5 percent) hold for all thresholds:", ok)


if __name__ == "__main__":
    main()
