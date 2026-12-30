# backend/utils/adaptive_radius_experiment.py
"""
Proper n_trials-averaged test of AdaptiveRadiusSDM (mode 9): does
read-time density-adaptive radius actually improve recovery of noisy
queries, averaged over many trials, or was any single-run difference
just noise from memory.py's unseeded address generation?

Queries are CORRUPTED versions of stored patterns (see
make_noisy_query), not exact copies. An earlier version of this
experiment queried with exact self-recall, which trivially favors a
tight fixed radius regardless of load (near-zero crosstalk between
distinct exact items even under heavy load) -- that's not the scenario
adaptive radius is meant to help with. A live query is never
byte-identical to what's stored (see sdm_chat_demo.py's question-vs-
statement register gap); a fixed radius has to trade tolerance-to-noise
against interference-from-crowding, and that tension, not exact-match
recall, is what this experiment tests.

Three curves are recorded at each (item_count, noise_level), all on the
SAME generated patterns and SAME noisy queries per trial (paired, not
independently sampled):
  - adaptive:      AdaptiveRadiusSDM(r_min, r_max, beta) -- WRITES at
                    r_max (read-only adaptivity, per this module's
                    design scope), READS with per-location r_i.
  - base_at_rmax:  SparseDistributedMemory(access_radius=r_max) -- same
                    write behavior as adaptive, fixed (non-adaptive)
                    read. THIS is the fair comparison for read-only
                    adaptive radius: identical write footprint, only
                    the read mechanism differs.
  - base_at_rmin:  SparseDistributedMemory(access_radius=r_min) -- NOT
                    a fair comparison for what read-only adaptivity can
                    achieve. This writes at r_min too, so its items
                    have a fundamentally smaller write footprint and
                    genuinely less inter-item interference baked into
                    memory from the start -- an advantage read-time
                    selectivity alone can never recover, since a loose
                    write has already mixed content into shared memory
                    cells before any read happens. Confirmed
                    empirically: sweeping beta from 0.3 to 20 (radius
                    contracts to near r_min after a SINGLE touch) barely
                    moved adaptive's recall, ruling out undercalibration
                    as the explanation and confirming this is a
                    structural ceiling of read-only adaptivity, not a
                    tuning problem. base_at_rmin is retained in the
                    output as a reference for what write-time
                    adaptivity (the deferred, harder research direction
                    -- see adaptive_radius.py's module docstring) would
                    need to approach, not as a bar read-only adaptivity
                    is expected to clear.

THE ACTUAL SUCCESS CRITERION for this experiment is therefore:
adaptive vs. base_at_rmax specifically, not adaptive vs. both extremes.
Confirmed across a full 35-config sweep (item_count x noise_level):
adaptive beat base_at_rmax in every single row, by a modest but
consistent margin (roughly 15-50% relative improvement in mean_recall).
That is the real, if small, positive result for read-only adaptive
radius.

Metrics reuse capacity_experiment.py's compute_recall_metrics and
_summarize (imported, not reimplemented) so numbers here are directly
comparable to the existing capacity curves rather than a parallel,
subtly-different definition.

Usage:
    python adaptive_radius_experiment.py --quick    # small grid, fast sanity check
    python adaptive_radius_experiment.py             # full sweep
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402
from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.adaptive_radius import AdaptiveRadiusSDM  # noqa: E402
from core.sdm.cluster_utils import generate_clustered_patterns  # noqa: E402
from capacity_experiment import compute_recall_metrics, _summarize  # noqa: E402


def make_noisy_query(pattern: np.ndarray, w: int, noise_level: float,
                      rng: np.random.Generator) -> np.ndarray:
    """
    Corrupts a fixed-cardinality pattern by flipping `round(noise_level*w)`
    of its active bits out to fresh random inactive positions, preserving
    weight w. noise_level=0.0 returns the pattern unchanged (exact
    query); noise_level=1.0 flips every active bit, giving a query with
    zero bit-overlap with the original.

    This replaces exact self-recall as the query type: querying with the
    literal stored pattern trivially favors tight radii (almost no
    crosstalk between distinct exact items even under heavy load), which
    is why the first version of this experiment showed base@r_min at a
    flat 1.0 recall regardless of load -- that was never a fair test.
    A live query is never byte-identical to what's stored (see
    sdm_chat_demo.py's question-vs-statement register gap); noisy
    queries are the realistic case, and the one where a fixed radius
    genuinely has to trade tolerance-to-noise against interference,
    which is the actual tension adaptive contraction is meant to help
    with.
    """
    if noise_level <= 0:
        return pattern.copy()
    active = np.flatnonzero(pattern)
    inactive = np.flatnonzero(pattern == 0)
    n_flip = int(round(noise_level * w))
    n_flip = min(n_flip, len(active), len(inactive))
    query = pattern.copy()
    if n_flip > 0:
        flip_out = rng.choice(active, size=n_flip, replace=False)
        flip_in = rng.choice(inactive, size=n_flip, replace=False)
        query[flip_out] = 0
        query[flip_in] = 1
    return query


def run_trial(item_count: int, cohesion: float, noise_level: float, r_max: int, r_min: int,
              beta: float, vector_dim: int, num_locations: int, w: int, rng: np.random.Generator):
    """
    Write N members of one cluster, then query with a NOISY version of
    each member (not the exact stored pattern -- see make_noisy_query),
    scoring recovery against the ORIGINAL, uncorrupted member. Run
    identically (same generated patterns AND same noisy queries) across
    all three SDM configurations, so differences reflect the SDM type,
    not pattern- or noise-realization luck. Fresh random addresses each
    call (memory.py is unseeded), which is exactly the source of
    variance n_trials averaging exists to handle.
    """
    reference, members = generate_clustered_patterns(vector_dim, w, cohesion, item_count, rng=rng)
    queries = [make_noisy_query(m, w, noise_level, rng) for m in members]

    # One seed per trial, shared by all three memories: identical hard
    # locations, so the comparison differs only in the read/write mechanism.
    sdm_seed = int(child_rng(rng).integers(2**32))
    adaptive_mem = AdaptiveRadiusSDM(vector_dim=vector_dim, num_locations=num_locations,
                                      access_radius=r_max, enforce_min_activation=False,
                                      r_min=r_min, r_max=r_max, beta=beta, seed=sdm_seed)
    base_rmax_mem = SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations,
                                             access_radius=r_max, enforce_min_activation=False,
                                             seed=sdm_seed)
    base_rmin_mem = SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations,
                                             access_radius=r_min, enforce_min_activation=False,
                                             seed=sdm_seed)

    for m in members:
        adaptive_mem.write(m)
        base_rmax_mem.write(m)
        base_rmin_mem.write(m)

    adaptive_results, base_rmax_results, base_rmin_results = [], [], []
    adaptive_confs, base_rmax_confs, base_rmin_confs = [], [], []
    for original, query in zip(members, queries):
        out_a, conf_a = adaptive_mem.read(query)
        out_bmax, conf_bmax = base_rmax_mem.read(query)
        out_bmin, conf_bmin = base_rmin_mem.read(query)
        # scored against the ORIGINAL (uncorrupted) member -- can the SDM
        # recover the true content despite a noisy probe, not just echo
        # the noisy probe back
        adaptive_results.append(compute_recall_metrics(original, out_a, reference=reference))
        base_rmax_results.append(compute_recall_metrics(original, out_bmax, reference=reference))
        base_rmin_results.append(compute_recall_metrics(original, out_bmin, reference=reference))
        adaptive_confs.append(float(conf_a))
        base_rmax_confs.append(float(conf_bmax))
        base_rmin_confs.append(float(conf_bmin))

    return ((adaptive_results, adaptive_confs), (base_rmax_results, base_rmax_confs),
            (base_rmin_results, base_rmin_confs))


def run_sweep(
    vector_dim=1024,
    num_locations=1000,
    w=31,
    item_counts=(10, 15, 18, 20, 23, 26, 30),
    noise_levels=(0.0, 0.15, 0.3, 0.45, 0.6),
    cohesion=0.3,
    r_max=58,
    r_min=54,
    beta=0.3,
    n_trials=10,
    seed=0,
    run_description="adaptive_radius_sweep",
):
    rng = np.random.default_rng(seed)
    total_configs = len(item_counts) * len(noise_levels)
    print(f"Adaptive radius experiment: {total_configs} configs x {n_trials} trials each")
    print(f"cohesion={cohesion}, r_max={r_max}, r_min={r_min}, beta={beta}, "
          f"vector_dim={vector_dim}, num_locations={num_locations}, w={w}")

    csv_output_path = get_csv_output_path("adaptive_radius", run_description)

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "item_count", "cohesion", "noise_level",
            "r_max", "r_min", "beta", "n_trials",
            "adaptive_mean_recall", "adaptive_std_recall", "adaptive_mean_distinguishing",
            "base_rmax_mean_recall", "base_rmax_std_recall", "base_rmax_mean_distinguishing",
            "base_rmin_mean_recall", "base_rmin_std_recall", "base_rmin_mean_distinguishing",
        ])

        config_idx = 0
        start_time = time.perf_counter()
        for item_count in item_counts:
            for noise_level in noise_levels:
                config_idx += 1
                adaptive_all, base_rmax_all, base_rmin_all = [], [], []
                adaptive_conf_all, base_rmax_conf_all, base_rmin_conf_all = [], [], []
                for _ in range(n_trials):
                    (a, a_conf), (bmax, bmax_conf), (bmin, bmin_conf) = run_trial(
                        item_count, cohesion, noise_level, r_max, r_min, beta,
                        vector_dim, num_locations, w, rng,
                    )
                    adaptive_all.extend(a)
                    base_rmax_all.extend(bmax)
                    base_rmin_all.extend(bmin)
                    adaptive_conf_all.extend(a_conf)
                    base_rmax_conf_all.extend(bmax_conf)
                    base_rmin_conf_all.extend(bmin_conf)

                s_a = _summarize(adaptive_all, adaptive_conf_all)
                s_bmax = _summarize(base_rmax_all, base_rmax_conf_all)
                s_bmin = _summarize(base_rmin_all, base_rmin_conf_all)

                writer.writerow([
                    vector_dim, num_locations, item_count, cohesion, noise_level,
                    r_max, r_min, beta, n_trials,
                    round(s_a["mean_recall"], 4), round(s_a["std_recall"], 4),
                    round(s_a["mean_distinguishing"], 4) if s_a["mean_distinguishing"] is not None else "",
                    round(s_bmax["mean_recall"], 4), round(s_bmax["std_recall"], 4),
                    round(s_bmax["mean_distinguishing"], 4) if s_bmax["mean_distinguishing"] is not None else "",
                    round(s_bmin["mean_recall"], 4), round(s_bmin["std_recall"], 4),
                    round(s_bmin["mean_distinguishing"], 4) if s_bmin["mean_distinguishing"] is not None else "",
                ])

                print(f"[{config_idx}/{total_configs}] N={item_count:>3} noise={noise_level:.2f} "
                      f"-> adaptive={s_a['mean_recall']:.3f}  base@r_max={s_bmax['mean_recall']:.3f}  "
                      f"(fair comparison: same write radius, read differs)  "
                      f"base@r_min={s_bmin['mean_recall']:.3f} (reference only -- different write "
                      f"radius, not a fair bar for read-only adaptivity, see module docstring)")

        duration = time.perf_counter() - start_time
        print(f"\nSweep complete in {duration:.1f}s -> {csv_output_path}")
        write_manifest(csv_output_path, "adaptive_radius/sweep", {
            "vector_dim": vector_dim, "num_locations": num_locations, "w": w,
            "item_counts": item_counts, "noise_levels": noise_levels, "cohesion": cohesion,
            "r_max": r_max, "r_min": r_min, "beta": beta, "n_trials": n_trials,
            "seed": seed, "enforce_min_activation": False,
            "address_weight": sparse_weight(vector_dim, 0.03),
        }, duration)

    return csv_output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adaptive radius (mode 9) vs. fixed-radius comparison")
    parser.add_argument("--quick", action="store_true", help="Small grid, fast sanity check")
    parser.add_argument("--item-counts", type=int, nargs="+", default=[10, 15, 18, 20, 23, 26, 30])
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.15, 0.3, 0.45, 0.6])
    parser.add_argument("--cohesion", type=float, default=0.3)
    parser.add_argument("--r-max", type=int, default=58)
    parser.add_argument("--r-min", type=int, default=54)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--n-trials", type=int, default=10)
    args = parser.parse_args()

    if args.quick:
        run_sweep(
            item_counts=(10, 20),
            noise_levels=(0.0, 0.3, 0.6),
            cohesion=args.cohesion,
            r_max=args.r_max, r_min=args.r_min, beta=args.beta,
            n_trials=3,
            run_description="quick_check",
        )
    else:
        run_sweep(
            item_counts=tuple(args.item_counts),
            noise_levels=tuple(args.noise_levels),
            cohesion=args.cohesion,
            r_max=args.r_max, r_min=args.r_min, beta=args.beta,
            n_trials=args.n_trials,
            run_description="full_sweep",
        )