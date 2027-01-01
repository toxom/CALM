"""I-75: does the 1/(1+d) read weighting change the E-04 conclusions?

Sigma (section 4.4) assumes an unweighted sum of counters; sdm.read() weights each
activated location by 1/(1+d). This script repeats E-04 (same seeds, same grid) and
reads every written memory twice, weighted (the engine default, so the weighted
columns must reproduce E-04 exactly) and unweighted.

Prediction (written before the run): the two modes differ by less than the
seed-to-seed spread of R_dist and R_proto, so the crossings move by under 0.3 items.
Falsified if any crossing moves by more than 0.3 items or if the weighted columns
differ from the E-04 file.

Second check (--edge): the E-06 regime, gamma 0.3 and 0.4, k_c up to 48, where R_proto
crosses 0.5 (E-06a missed its tolerance there), same tolerance of 0.3 items.

Run from backend/:  python -m core.experiments.i75_read_mode
Quick check:        python -m core.experiments.i75_read_mode --seeds 2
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
from core.experiments.e04_bit_type_split import (  # noqa: E402
    N_DIM, NUM_LOCATIONS, R_VALUES, k_dist_star, crossing)
from core.experiments.e04_bit_type_split import GAMMAS as E04_GAMMAS, K_VALUES as E04_K  # noqa: E402

EDGE_GAMMAS = (0.3, 0.4)
EDGE_K = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48)
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402


def recall(sdm, members, reference, weighted):
    agg, proto, dist = [], [], []
    for m in members:
        out, _ = sdm.read(m, weighted=weighted)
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


def one_trial(gamma, r, k_c, rng):
    w = sparse_weight(N_DIM, 0.03)
    sdm = SparseDistributedMemory(
        vector_dim=N_DIM, num_locations=NUM_LOCATIONS, access_radius=r,
        enforce_min_activation=False, seed=int(child_rng(rng).integers(2**32)),
    )
    reference, members = generate_clustered_patterns(N_DIM, w, gamma, k_c, rng=rng)
    for m in members:
        sdm.write(m)
    return recall(sdm, members, reference, True), recall(sdm, members, reference, False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--edge", action="store_true",
                        help="E-06 regime instead of E-04: gamma 0.3 and 0.4, k_c up to 48")
    args = parser.parse_args()
    GAMMAS, K_VALUES = (EDGE_GAMMAS, EDGE_K) if args.edge else (E04_GAMMAS, E04_K)
    w = sparse_weight(N_DIM, 0.03)
    preds = {(g, r): k_dist_star(g, r, w)[0] for g in GAMMAS for r in R_VALUES}

    csv_path = get_csv_output_path("read_mode", "i75_edge" if args.edge else "i75")
    rows = []
    start = time.perf_counter()
    cols = ["seed", "gamma", "r", "k_c"] + [f"{m}_{c}" for m in ("w", "u") for c in ("agg", "proto", "dist")]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cols)
        for seed in range(args.seeds):
            for g in GAMMAS:
                for r in R_VALUES:
                    for k in K_VALUES:
                        rng = np.random.default_rng([seed, int(g * 100), r, k])
                        wt, un = one_trial(g, r, k, rng)
                        row = (seed, g, r, k) + wt + un
                        rows.append(row)
                        writer.writerow([x if i < 4 else ("" if x is None else round(x, 4))
                                         for i, x in enumerate(row)])
            print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)")
    seconds = time.perf_counter() - start

    def mean_at(g, r, k, col):
        v = [x[col] for x in rows if x[1] == g and x[2] == r and x[3] == k and x[col] is not None]
        return float(np.mean(v)) if v else None

    names = {0: "agg", 1: "proto", 2: "dist"}
    print("\nCrossing k_c at 0.5, weighted | unweighted, and k_dist*:")
    worst = 0.0
    for g in GAMMAS:
        for r in R_VALUES:
            line = []
            for j in (2, 1):  # R_dist, R_proto
                cs = []
                for off in (4, 7):
                    pts = [(k, mean_at(g, r, k, off + j)) for k in K_VALUES]
                    cs.append(crossing([(k, v) for k, v in pts if v is not None]))
                if cs[0] is not None and cs[1] is not None:
                    worst = max(worst, abs(cs[0] - cs[1]))
                fmt = lambda c: "none" if c is None else f"{c:.2f}"  # noqa: E731
                line.append(f"R_{names[j]} {fmt(cs[0])} | {fmt(cs[1])}")
            print(f"  gamma={g} r={r}: {'   '.join(line)}   (k_dist*={preds[(g, r)]:.2f})")
    print(f"\nLargest crossing shift between modes: {worst:.2f} items (tolerance 0.30)")

    print("\nMean over seeds and k_c of |unweighted - weighted| recall, and the share of trials that differ:")
    for j, nm in ((0, "R_agg"), (1, "R_proto"), (2, "R_dist")):
        d = [abs(x[7 + j] - x[4 + j]) for x in rows if x[4 + j] is not None and x[7 + j] is not None]
        print(f"  {nm}: mean abs diff {np.mean(d):.4f}, max {np.max(d):.4f}, differing {np.mean(np.array(d) > 0):.1%}")

    write_manifest(csv_path, "i75_read_mode",
                   {"seeds": args.seeds, "edge": args.edge, "gammas": list(GAMMAS), "r": list(R_VALUES),
                    "k_c": list(K_VALUES), "n": N_DIM, "locations": NUM_LOCATIONS, "w": w,
                    "enforce_min_activation": False},
                   seconds)
    print(f"\nResults: {csv_path}")


if __name__ == "__main__":
    main()
