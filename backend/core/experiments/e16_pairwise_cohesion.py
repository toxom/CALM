"""E-16 (I-16, I-17): pairwise overlap of two cluster members as a function of the centre cohesions.

Exact expectations of n_11 = |x AND y| for the generator in core/sdm/cluster_utils.py
(shared bits: a uniform subset of the centre's support; the other w - s bits: uniform outside it).

Within one cluster (cohesion g, s = round(g w)):
    E n11 = s^2 / w + (w - s)^2 / (n - w)
Between clusters c, c' (centre overlap o = |mu_c AND mu_c'|, omega = o / w, s, s' shared counts):
    E n11 = o s s'/w^2 + (w-o) s (w-s')/(w (n-w)) + (w-o) (w-s) s'/(w (n-w)) + (n-2w+o) (w-s)(w-s')/(n-w)^2
Leading term gamma_c gamma_c' omega w; the remaining terms are of order w^2/n.

Run from backend/:  python -m core.experiments.e16_pairwise_cohesion
"""
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))

from core.sdm.cluster_utils import generate_clustered_patterns, generate_reference_pattern  # noqa: E402

N, W = 1024, 31


def within(g, n=N, w=W):
    s = int(round(g * w))
    return s * s / w + (w - s) ** 2 / (n - w)


def between(g, g2, omega, n=N, w=W):
    s, s2, o = int(round(g * w)), int(round(g2 * w)), int(round(omega * w))
    return (o * s * s2 / w**2 + (w - o) * s * (w - s2) / (w * (n - w))
            + (w - o) * (w - s) * s2 / (w * (n - w)) + (n - 2 * w + o) * (w - s) * (w - s2) / (n - w) ** 2)


def sim_within(g, trials, rng):
    tot = 0.0
    for _ in range(trials):
        _, (x, y) = generate_clustered_patterns(N, W, g, 2, rng=rng)
        tot += int(x @ y)
    return tot / trials


def sim_between(g, g2, omega, trials, rng):
    tot = 0.0
    for _ in range(trials):
        ref1 = generate_reference_pattern(N, W, rng)
        _, (ref2,) = generate_clustered_patterns(N, W, omega, 1, reference=ref1, rng=rng)
        _, (x,) = generate_clustered_patterns(N, W, g, 1, reference=ref1, rng=rng)
        _, (y,) = generate_clustered_patterns(N, W, g2, 1, reference=ref2, rng=rng)
        tot += int(x @ y)
    return tot / trials


def main(trials=20000):
    rng = np.random.default_rng(16)
    print(f"n = {N}, w = {W}; independent baseline w^2/n = {W * W / N:.3f}")
    print("\nWithin one cluster: E n11 (formula | simulation | leading term g^2 w)")
    ok = True
    for g in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
        f, s = within(g), sim_within(g, trials, rng)
        ok &= abs(f - s) < 0.05
        print(f"  g {g:.1f}: {f:7.3f} | {s:7.3f} | {g * g * W:6.3f}")
    print("\nBetween clusters: E n11 (formula | simulation | leading term g g' omega w)")
    for g, g2, om in ((0.5, 0.5, 0.0), (0.5, 0.5, 0.3), (0.5, 0.7, 0.3), (0.7, 0.7, 0.5), (0.9, 0.9, 0.3), (0.9, 0.9, 0.7)):
        f, s = between(g, g2, om), sim_between(g, g2, om, trials, rng)
        ok &= abs(f - s) < 0.05
        print(f"  g {g:.1f}, g' {g2:.1f}, omega {om:.1f}: {f:7.3f} | {s:7.3f} | {g * g2 * om * W:6.3f}")
    print("\nAll formula values within 0.05 of the simulation:", ok)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
