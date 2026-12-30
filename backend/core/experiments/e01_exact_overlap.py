#!/usr/bin/env python3
"""
E-01: exact activation-overlap O for fixed-weight addresses.

Question: what is O(n11, r) = P(y active | x active) for a hard location whose
address is a uniformly random w_addr-subset of {0..n-1}, when x and y are
fixed-weight patterns sharing n11 ones, and a location is active for a pattern
when Hamming distance <= r?

Exact, no Monte Carlo: the address splits into the four bit categories
(shared 11, x-only 10, y-only 01, neither 00) with a multivariate
hypergeometric law; O is a ratio of two integer sums (about w^3 terms).

Baselines
  disjoint     n11 = 0                  (what cohesion_to_counts gives at gamma = 0)
  independent  O = p_r (marginal)       (two independent random patterns; exact by
                                         symmetry: given the address, ov_x and ov_y
                                         are independent with the same law)
  n11 = 1      the typical n11 of independent patterns, since w^2/n is about 0.9

Usage (from backend/):
  python -m core.experiments.e01_exact_overlap
  python -m core.experiments.e01_exact_overlap --samples 200000   # also compare with sdm_core
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from math import comb
from pathlib import Path

N = 1024
CONFIGS = [(30, 30), (31, 31), (30, 31)]  # (w_addr, w_pattern)
R_RANGE = range(48, 65)
PAPER_O0 = {56: 0.0450, 58: 0.2309, 60: 0.6089}  # paper's O(0, r), section 4.4 table
N11_GRID = [0, 1, 5, 10, 15, 20, 25, 30]


def threshold(w_a: int, w_p: int, r: int) -> int:
    """Smallest overlap with a pattern such that distance <= r."""
    return max(0, -(-(w_a + w_p - r) // 2))


def activation(n: int, w_a: int, w_x: int, w_y: int, n11: int, r: int):
    """Return (p_x, p_both, O) exactly; O is None when x can never activate."""
    n10, n01 = w_x - n11, w_y - n11
    n00 = n - n11 - n10 - n01
    mx, my = threshold(w_a, w_x, r), threshold(w_a, w_y, r)
    c00 = [comb(n00, k) for k in range(w_a + 1)]
    px = both = 0
    for k11 in range(0, min(n11, w_a) + 1):
        a = comb(n11, k11)
        for k10 in range(0, min(n10, w_a - k11) + 1):
            b = a * comb(n10, k10)
            ovx = k11 + k10
            for k01 in range(0, min(n01, w_a - k11 - k10) + 1):
                k00 = w_a - k11 - k10 - k01
                if k00 > n00:
                    continue
                if ovx < mx:
                    continue
                ways = b * comb(n01, k01) * c00[k00]
                px += ways
                if k11 + k01 >= my:
                    both += ways
    total = comb(n, w_a)
    if px == 0:
        return 0.0, 0.0, None
    return px / total, both / total, both / px


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=0, help="if >0 and sdm_core is importable, compare against it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="api/tests/SDMPreMark/overlap_exact")
    args = ap.parse_args()

    try:
        import sdm_core  # noqa: F401
        have_rust = True
    except ImportError:
        have_rust = False

    rows = []
    t0 = time.time()
    total_steps = len(CONFIGS) * len(R_RANGE)
    step = 0
    print(f"E-01: {total_steps} (weights, r) steps; Rust comparison "
          f"{'on, ' + str(args.samples) + ' samples' if args.samples > 0 and have_rust else 'off'}", flush=True)
    for w_a, w_p in CONFIGS:
        for r in R_RANGE:
            step += 1
            print(f"  [{step:>2}/{total_steps}] w_addr={w_a} w={w_p} r={r}  elapsed {time.time() - t0:5.1f}s", flush=True)
            p_r, _, _ = activation(N, w_a, w_p, w_p, 0, r)
            for n11 in N11_GRID + [w_p]:
                if n11 > w_p:
                    continue
                px, pb, o = activation(N, w_a, w_p, w_p, n11, r)
                row = dict(w_addr=w_a, w_pat=w_p, r=r, n11=n11, gamma=round(n11 / w_p, 4),
                           p_x=px, O=o, O_independent=p_r)
                if args.samples > 0 and have_rust and o is not None:
                    import sdm_core
                    n10, n01 = w_p - n11, w_p - n11
                    mc = sdm_core.sparse_address_overlap_fraction_fixed_weight(
                        n=N, w_addr=w_a, n11=n11, n10=n10, n01=n01, n00=N - n11 - n10 - n01,
                        r=r, samples=args.samples, seed=args.seed)
                    row["O_rust"] = mc
                rows.append(row)

    print("Checking monotonicity in n11 ...", flush=True)
    # monotonicity of O in n11 (I-26), checked on all n11 = 0..w at r = 56, 58, 60
    viol = []
    for w_a, w_p in CONFIGS:
        for r in (56, 58, 60):
            prev = -1.0
            for n11 in range(0, w_p + 1):
                _, _, o = activation(N, w_a, w_p, w_p, n11, r)
                if o is None:
                    continue
                if o + 1e-15 < prev:
                    viol.append((w_a, w_p, r, n11, prev, o))
                prev = o

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    existing = list(out.glob("overlap_exact_*.csv"))
    num = len(existing) + 1
    base = f"overlap_exact_{num:03d}_baseline_{stamp}"
    keys = ["w_addr", "w_pat", "r", "n11", "gamma", "p_x", "O", "O_independent"] + (["O_rust"] if any("O_rust" in x for x in rows) else [])
    with open(out / f"{base}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    manifest = dict(experiment="E-01", commit=git_commit(), n=N, configs=CONFIGS, r_range=[R_RANGE.start, R_RANGE.stop - 1],
                    samples=args.samples, seed=args.seed, rust_compared=bool(args.samples > 0 and have_rust),
                    monotonicity_violations=len(viol), seconds=round(time.time() - t0, 1))
    (out / f"{base}.json").write_text(json.dumps(manifest, indent=2))

    # ---- report ----
    print(f"E-01 exact overlap, n={N}, commit {manifest['commit']}, {manifest['seconds']}s\n")
    print("Paper table check: O(0, r) disjoint vs independent p_r, and k* = 1 + 1/O")
    print(f"{'w_addr':>6} {'w_pat':>5} {'r':>3} {'paper':>8} {'disjoint':>9} {'n11=1':>8} {'indep p_r':>10} {'k*_disj':>8} {'k*_indep':>9}")
    for w_a, w_p in CONFIGS:
        for r in (56, 58, 60):
            d = next(x for x in rows if (x["w_addr"], x["w_pat"], x["r"], x["n11"]) == (w_a, w_p, r, 0))
            one = next(x for x in rows if (x["w_addr"], x["w_pat"], x["r"], x["n11"]) == (w_a, w_p, r, 1))
            def f(v):
                return "n/a" if v is None else f"{v:.4f}"
            ks = lambda v: "n/a" if not v else f"{1 + 1 / v:.2f}"
            print(f"{w_a:>6} {w_p:>5} {r:>3} {PAPER_O0[r]:>8.4f} {f(d['O']):>9} {f(one['O']):>8} {d['O_independent']:>10.4f} {ks(d['O']):>8} {ks(d['O_independent']):>9}")
    print(f"\nMonotone in n11 at r=56,58,60: {'yes' if not viol else 'NO'} ({len(viol)} violations)")
    sat = {(w_a, w_p): w_a + w_p for w_a, w_p in CONFIGS}
    print("Saturation (all locations active, O = 1) from r >= w_addr + w_pat:", sat)
    if manifest["rust_compared"]:
        pts = [x for x in rows if x.get("O_rust") is not None and x["O"] is not None and x["O_rust"] >= 0]
        zs, thin = [], 0
        for x in pts:
            k = x["p_x"] * args.samples  # expected number of active samples
            if k < 30:
                thin += 1
                continue
            se = (max(x["O"] * (1 - x["O"]), 1e-9) / k) ** 0.5
            zs.append(abs(x["O"] - x["O_rust"]) / se)
        print(f"\nRust vs exact: {len(zs)} points with >= 30 active samples, worst z = {max(zs):.2f}, "
              f"{sum(z > 3 for z in zs)} above 3 standard errors; {thin} thin points excluded (too few active samples)")
    print(f"\nWrote {out / (base + '.csv')}")


if __name__ == "__main__":
    main()
