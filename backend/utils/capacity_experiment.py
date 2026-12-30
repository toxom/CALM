"""
Live capacity / C-vs-many experiment (checklist item, and the direct
evidence source for the Capacity Degradation Corollary, Section 4.3 of
the R3 paper).

Reports TWO separate recall metrics per item, not one:

  - active_bit_recall: recovery of the item's full active-bit set,
    including bits it shares with its cluster's reference pattern.
    Dominated by shared/"prototype" content at high cohesion -- this is
    wave-mode / field-like recovery (Section 7's r* duality argument).

  - distinguishing_recall: recovery restricted to ONLY the bits that
    make this item different from its cluster's reference (positions
    where the item is 1 and the reference is 0). This is particle-mode
    / individuating recovery -- "can the SDM tell item #37 apart from
    its siblings," not "can it recover the cluster's gist."

    At cohesion=1.0 an item has zero individuating bits by construction
    (it's identical to the reference) -- distinguishing_recall is
    undefined (None) for those items and excluded from the mean, not
    silently treated as 0 or 1.

Conflating these two into one number is exactly what made the first
version of this script's cohesion=0.9 results look confusing: aggregate
recall stayed flat near 0.90 regardless of item count, which reads as
"cohesion protects capacity" until you check distinguishing_recall
specifically and find individuating information was never recovered at
any scale -- the flat 0.90 was prototype recovery, not evidence the SDM
was successfully storing 300 distinct items.

Requires the memory.py patch (memory_floor_patch.py) to be applied first
-- enforce_min_activation must exist as a constructor argument.

Usage:
    python capacity_experiment.py              # full grid
    python capacity_experiment.py --quick       # small grid, fast sanity check
    python capacity_experiment.py --cliff       # dense item-count sweep, num_clusters in {1,4}
    python capacity_experiment.py --percluster  # per-cluster k_c* correction, num_clusters in {1,2,3,4,6,8}
    python capacity_experiment.py --percluster --quick   # fast sanity check of the above
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402  (reuse existing CSV convention)
from core.sdm.memory import SparseDistributedMemory, child_rng, sparse_weight  # noqa: E402
from core.sdm.cluster_utils import (  # noqa: E402
    generate_reference_pattern,
    generate_clustered_patterns,
)


def generate_experiment_patterns(vector_dim, w, cohesion, item_count, num_clusters,
                                  cross_cohesion=0.05, rng=None):
    """
    Build item_count patterns split across num_clusters clusters.

    Returns a list of (pattern, reference) tuples -- the reference is kept
    alongside each pattern so distinguishing_recall can later identify
    exactly which bits are individuating (pattern=1, reference=0) for
    that specific item, rather than needing to re-derive cluster
    membership after the fact.

    num_clusters=1: one cluster, all item_count members at the given
    intra-cluster cohesion around a single reference.

    num_clusters>1: item_count // num_clusters members per cluster.
    Cluster references are generated in a "star" arrangement -- cluster 1's
    reference is drawn fresh, and each subsequent cluster's reference is
    generated as a single member of cluster 1's reference at cross_cohesion.
    This directly controls separation from cluster 1, but NOT necessarily
    pairwise separation between clusters 2..N -- an approximation, noted
    here rather than silently assumed. Already general in num_clusters (no
    hardcoded 4), which is what makes the num_clusters in {1,2,3,6,8}
    extension below possible without touching this function.
    """
    rng = rng or np.random.default_rng()
    per_cluster = max(1, item_count // num_clusters)

    if num_clusters == 1:
        reference, members = generate_clustered_patterns(vector_dim, w, cohesion, item_count, rng=rng)
        return [(m, reference) for m in members]

    pairs = []
    cluster1_ref = generate_reference_pattern(vector_dim, w, rng)
    _, cluster1_members = generate_clustered_patterns(
        vector_dim, w, cohesion, per_cluster, reference=cluster1_ref, rng=rng
    )
    pairs.extend((m, cluster1_ref) for m in cluster1_members)

    for _ in range(num_clusters - 1):
        _, (ref_c,) = generate_clustered_patterns(
            vector_dim, w, cross_cohesion, 1, reference=cluster1_ref, rng=rng
        )
        _, members_c = generate_clustered_patterns(
            vector_dim, w, cohesion, per_cluster, reference=ref_c, rng=rng
        )
        pairs.extend((m, ref_c) for m in members_c)

    return pairs


def compute_recall_metrics(pattern, output, reference=None, failure_threshold=0.9):
    """
    Full-vector match_ratio is misleading for sparse patterns (background
    zeros dominate) -- report active-bit recall/precision instead, PLUS
    distinguishing_recall when a reference is supplied (see module
    docstring for why these need to be two separate numbers).
    """
    pattern = np.asarray(pattern)
    output = np.asarray(output)
    true_active = pattern == 1
    pred_active = output == 1

    n_true_active = int(np.sum(true_active))
    n_pred_active = int(np.sum(pred_active))
    n_correct_active = int(np.sum(true_active & pred_active))

    recall = n_correct_active / n_true_active if n_true_active > 0 else 0.0
    precision = n_correct_active / n_pred_active if n_pred_active > 0 else 0.0
    match_ratio = float(np.mean(pattern == output))

    distinguishing_recall = None
    if reference is not None:
        reference = np.asarray(reference)
        individuating = true_active & (reference == 0)  # bits unique to this item, not shared with reference
        n_individuating = int(np.sum(individuating))
        if n_individuating > 0:
            n_individuating_correct = int(np.sum(individuating & pred_active))
            distinguishing_recall = n_individuating_correct / n_individuating
        # else stays None -- item is identical to its reference (cohesion=1.0),
        # individuation is undefined, not 0 or 1.

    return {
        "match_ratio": match_ratio,
        "active_bit_recall": recall,
        "active_bit_precision": precision,
        "distinguishing_recall": distinguishing_recall,
        "recall_failure": recall < failure_threshold,
    }


def run_single_trial(vector_dim, num_locations, item_count, cohesion, r, num_clusters,
                      cross_cohesion, rng):
    """One write-everything-then-read-everything trial. Returns per-item
    recall metrics (see compute_recall_metrics)."""
    sdm = SparseDistributedMemory(
        vector_dim=vector_dim,
        num_locations=num_locations,
        access_radius=r,
        enforce_min_activation=False,  # clean measurement -- see memory_floor_patch.py
        seed=int(child_rng(rng).integers(2**32)),  # hard locations seeded, pattern stream untouched
    )

    pairs = generate_experiment_patterns(
        vector_dim, round(vector_dim * 0.03), cohesion, item_count, num_clusters,
        cross_cohesion=cross_cohesion, rng=rng,
    )

    for p, _ref in pairs:
        sdm.write(p)

    results = []
    confidences = []
    for p, ref in pairs:
        output, confidence = sdm.read(p)
        results.append(compute_recall_metrics(p, output, reference=ref))
        confidences.append(float(confidence))

    return results, confidences


def _summarize(all_results, all_confidences):
    """Shared reduction from a list of per-item metric dicts + confidences
    down to the aggregate row fields written to CSV. Factored out so the
    pooled-N sweep and the per-cluster sweep can't drift apart on how a
    config's numbers are computed."""
    recalls = [res["active_bit_recall"] for res in all_results]
    precisions = [res["active_bit_precision"] for res in all_results]
    match_ratios = [res["match_ratio"] for res in all_results]
    distinguishing = [
        res["distinguishing_recall"] for res in all_results
        if res["distinguishing_recall"] is not None
    ]

    return {
        "mean_recall": float(np.mean(recalls)),
        "std_recall": float(np.std(recalls)),  # population std across all per-item recalls
        "min_recall": float(np.min(recalls)),
        "mean_precision": float(np.mean(precisions)),
        "mean_distinguishing": float(np.mean(distinguishing)) if distinguishing else None,
        "n_distinguishing": len(distinguishing),
        "frac_failure": float(np.mean([res["recall_failure"] for res in all_results])),
        "mean_conf": float(np.mean(all_confidences)),
        "mean_match": float(np.mean(match_ratios)),
    }


def run_capacity_sweep(
    vector_dim=1024,
    num_locations=1000,
    item_counts=(50, 200, 500, 1000, 2000),
    cohesion_values=(0.0, 0.5, 0.9),
    r_values=(56, 58, 60, 65),
    num_clusters_values=(1, 4),
    cross_cohesion=0.05,
    n_trials=1,
    failure_threshold=0.9,
    seed=0,
    run_description="cluster_recall",
):
    """
    Full grid sweep. Writes one CSV row per (item_count, cohesion, r,
    num_clusters) config, averaged over n_trials fresh SDM instances.

    Parametrized on pooled item_count -- use run_percluster_sweep instead
    when the question is specifically about per-cluster membership size
    (see that function's docstring).
    """
    rng = np.random.default_rng(seed)

    total_configs = len(item_counts) * len(cohesion_values) * len(r_values) * len(num_clusters_values)
    print(f"Capacity sweep: {total_configs} configs x {n_trials} trials each")
    print(f"n={vector_dim}, num_locations={num_locations}, failure_threshold={failure_threshold}")

    csv_output_path = get_csv_output_path("capacity", run_description)

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "item_count", "cohesion", "r", "num_clusters",
            "cross_cohesion", "n_trials", "mean_active_recall", "std_active_recall", "min_active_recall",
            "mean_active_precision", "mean_distinguishing_recall", "n_distinguishing_samples",
            "frac_recall_failure", "mean_confidence", "mean_match_ratio",
        ])

        config_idx = 0
        start_time = time.perf_counter()
        for item_count in item_counts:
            for cohesion in cohesion_values:
                for r in r_values:
                    for num_clusters in num_clusters_values:
                        config_idx += 1
                        all_results = []
                        all_confidences = []
                        for _ in range(n_trials):
                            results, confidences = run_single_trial(
                                vector_dim, num_locations, item_count, cohesion, r,
                                num_clusters, cross_cohesion, rng,
                            )
                            all_results.extend(results)
                            all_confidences.extend(confidences)

                        s = _summarize(all_results, all_confidences)

                        writer.writerow([
                            vector_dim, num_locations, item_count, cohesion, r, num_clusters,
                            cross_cohesion, n_trials, round(s["mean_recall"], 4), round(s["std_recall"], 4),
                            round(s["min_recall"], 4),
                            round(s["mean_precision"], 4),
                            round(s["mean_distinguishing"], 4) if s["mean_distinguishing"] is not None else "",
                            s["n_distinguishing"],
                            round(s["frac_failure"], 4), round(s["mean_conf"], 4), round(s["mean_match"], 4),
                        ])

                        dist_str = f"{s['mean_distinguishing']:.3f}" if s["mean_distinguishing"] is not None else "n/a"
                        print(
                            f"[{config_idx}/{total_configs}] items={item_count:>4} "
                            f"cohesion={cohesion:.2f} r={r} clusters={num_clusters} "
                            f"-> active_recall={s['mean_recall']:.3f} (std={s['std_recall']:.3f}) "
                            f"distinguishing={dist_str} frac_failure={s['frac_failure']:.3f}"
                        )

        duration = time.perf_counter() - start_time
        print(f"\nSweep complete in {duration:.1f}s -> {csv_output_path}")
        write_manifest(csv_output_path, "capacity/capacity_sweep", {
            "vector_dim": vector_dim, "num_locations": num_locations, "item_counts": item_counts, "cohesion_values": cohesion_values, "r_values": r_values, "num_clusters_values": num_clusters_values,
            "cross_cohesion": cross_cohesion, "n_trials": n_trials, "failure_threshold": failure_threshold,
            "seed": seed, "enforce_min_activation": False,
            "address_weight": sparse_weight(vector_dim, 0.03), "pattern_weight": round(vector_dim * 0.03),
        }, duration)

    return csv_output_path


def run_percluster_sweep(
    vector_dim=1024,
    num_locations=1000,
    per_cluster_values=(15, 18, 20, 22, 23, 24, 26, 30, 35, 40),
    num_clusters_values=(1, 2, 3, 4, 6, 8),
    cohesion_values=(0.0,),
    r_values=(56,),
    cross_cohesion=0.05,
    n_trials=8,
    failure_threshold=0.9,
    seed=0,
    run_description="percluster_correction",
):
    """
    Per-cluster k_c* correction sweep (immediate next step per the R3
    checklist). Extends num_clusters coverage from {1, 4} to
    {1, 2, 3, 4, 6, 8}.

    Motivation: the single-cluster derived boundary predicts k_c*(gamma,r)
    as a function of the POOLED item count N. The cliff sweep confirmed
    this almost exactly for num_clusters=1 (measured collapse at N~=22-23
    vs. predicted 23.25 at r=56). But num_clusters=4 showed a NON-monotonic
    collapse across N=20-25 in that same sweep -- inconsistent with
    plugging pooled N into the single-cluster formula.

    Working hypothesis: k_c* actually governs each cluster's own collapse
    independently, as a function of PER-CLUSTER membership, not pooled N.
    Under that hypothesis, a cluster with e.g. 23 members should sit near
    its own individual collapse point regardless of how many other,
    non-interfering clusters are also resident in memory (mean-field
    interference from other clusters is governed by cross_cohesion /
    separation, not counted as if it were more same-cluster load).

    This function tests that directly by parametrizing on per_cluster
    (the thing the formula should predict) rather than on item_count
    (the thing the single-cluster formula was fit to). For a fixed
    per_cluster value, item_count = per_cluster * num_clusters grows with
    num_clusters -- so if collapse still lines up at the same per_cluster
    value across all num_clusters despite very different pooled N, that
    confirms the per-cluster hypothesis over the pooled-N formula. If
    instead collapse tracks pooled N (i.e. shifts to a smaller per_cluster
    value as num_clusters grows), the single-cluster formula with pooled N
    was actually right and num_clusters=4's earlier non-monotonicity was
    something else (e.g. an artifact of the star cross_cohesion geometry
    at low per-cluster counts).

    distinguishing_recall is tracked per-cluster-member as usual; at
    cohesion=0.0 every item's individuating bits are its entire active set,
    so distinguishing_recall and active_bit_recall should coincide here --
    included anyway as a consistency check.
    """
    rng = np.random.default_rng(seed)
    total_configs = len(per_cluster_values) * len(num_clusters_values) * len(cohesion_values) * len(r_values)
    print(f"Per-cluster correction sweep: {total_configs} configs x {n_trials} trials each")
    print(f"n={vector_dim}, num_locations={num_locations}, failure_threshold={failure_threshold}")

    csv_output_path = get_csv_output_path("capacity", run_description)

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "per_cluster", "num_clusters", "item_count",
            "cohesion", "r", "cross_cohesion", "n_trials",
            "mean_active_recall", "std_active_recall", "min_active_recall",
            "mean_active_precision", "mean_distinguishing_recall", "n_distinguishing_samples",
            "frac_recall_failure", "mean_confidence", "mean_match_ratio",
        ])

        config_idx = 0
        start_time = time.perf_counter()
        for per_cluster in per_cluster_values:
            for num_clusters in num_clusters_values:
                item_count = per_cluster * num_clusters
                for cohesion in cohesion_values:
                    for r in r_values:
                        config_idx += 1
                        all_results = []
                        all_confidences = []
                        for _ in range(n_trials):
                            results, confidences = run_single_trial(
                                vector_dim, num_locations, item_count, cohesion, r,
                                num_clusters, cross_cohesion, rng,
                            )
                            all_results.extend(results)
                            all_confidences.extend(confidences)

                        s = _summarize(all_results, all_confidences)

                        writer.writerow([
                            vector_dim, num_locations, per_cluster, num_clusters, item_count,
                            cohesion, r, cross_cohesion, n_trials,
                            round(s["mean_recall"], 4), round(s["std_recall"], 4), round(s["min_recall"], 4),
                            round(s["mean_precision"], 4),
                            round(s["mean_distinguishing"], 4) if s["mean_distinguishing"] is not None else "",
                            s["n_distinguishing"],
                            round(s["frac_failure"], 4), round(s["mean_conf"], 4), round(s["mean_match"], 4),
                        ])

                        dist_str = f"{s['mean_distinguishing']:.3f}" if s["mean_distinguishing"] is not None else "n/a"
                        print(
                            f"[{config_idx}/{total_configs}] per_cluster={per_cluster:>3} "
                            f"clusters={num_clusters} (N={item_count:>4}) cohesion={cohesion:.2f} r={r} "
                            f"-> active_recall={s['mean_recall']:.3f} (std={s['std_recall']:.3f}) "
                            f"distinguishing={dist_str} frac_failure={s['frac_failure']:.3f}"
                        )

        duration = time.perf_counter() - start_time
        print(f"\nSweep complete in {duration:.1f}s -> {csv_output_path}")
        write_manifest(csv_output_path, "capacity/percluster_sweep", {
            "vector_dim": vector_dim, "num_locations": num_locations, "per_cluster_values": per_cluster_values, "num_clusters_values": num_clusters_values, "cohesion_values": cohesion_values, "r_values": r_values,
            "cross_cohesion": cross_cohesion, "n_trials": n_trials, "failure_threshold": failure_threshold,
            "seed": seed, "enforce_min_activation": False,
            "address_weight": sparse_weight(vector_dim, 0.03), "pattern_weight": round(vector_dim * 0.03),
        }, duration)

    return csv_output_path


def run_scaled_locations_sweep(
    vector_dim=1024,
    base_locations_per_cluster=1000,
    per_cluster_values=(15, 20, 23, 25, 30),
    num_clusters_values=(1, 2, 4),
    cohesion_values=(0.5,),
    r_values=(56,),
    cross_cohesion=0.05,
    n_trials=5,
    failure_threshold=0.9,
    seed=0,
    run_description="percluster_scaled_locations",
):
    """
    Tests whether the hard-location pool -- not cluster identity -- is the
    resource actually being exhausted in run_percluster_sweep's collapse.

    run_percluster_sweep held num_locations FIXED while num_clusters grew,
    and found recall collapsed with pooled N regardless of per-cluster
    size -- e.g. per_cluster=15 held constant, num_clusters=1 -> recall
    0.92, num_clusters=4 -> recall 0.0000. That's consistent with a single
    shared address pool of num_locations being exhausted by total resident
    items, not with cluster-partitioned capacity.

    This function scales num_locations = base_locations_per_cluster *
    num_clusters, i.e. gives each cluster its own proportional share of
    the location budget, matching what "per-cluster capacity" would
    require if it existed as an independent resource. If THIS restores
    something close to the single-cluster recall curve at each
    per_cluster value regardless of num_clusters, that confirms the
    location pool (not cluster count per se) is the true constraint, and
    capacity is fully explained by items-per-available-locations rather
    than needing any cluster-specific correction term. If recall still
    degrades with num_clusters even after this scaling, some other
    cluster-specific interference mechanism is also at play (e.g. cross-
    cluster address collisions that don't shrink even as the pool grows).
    """
    rng = np.random.default_rng(seed)
    total_configs = len(per_cluster_values) * len(num_clusters_values) * len(cohesion_values) * len(r_values)
    print(f"Scaled-locations sweep: {total_configs} configs x {n_trials} trials each")
    print(f"n={vector_dim}, base_locations_per_cluster={base_locations_per_cluster}, "
          f"failure_threshold={failure_threshold}")

    csv_output_path = get_csv_output_path("capacity", run_description)

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "base_locations_per_cluster", "per_cluster", "num_clusters",
            "item_count", "cohesion", "r", "cross_cohesion", "n_trials",
            "mean_active_recall", "std_active_recall", "min_active_recall",
            "mean_active_precision", "mean_distinguishing_recall", "n_distinguishing_samples",
            "frac_recall_failure", "mean_confidence", "mean_match_ratio",
        ])

        config_idx = 0
        start_time = time.perf_counter()
        for per_cluster in per_cluster_values:
            for num_clusters in num_clusters_values:
                num_locations = base_locations_per_cluster * num_clusters
                item_count = per_cluster * num_clusters
                for cohesion in cohesion_values:
                    for r in r_values:
                        config_idx += 1
                        all_results = []
                        all_confidences = []
                        for _ in range(n_trials):
                            results, confidences = run_single_trial(
                                vector_dim, num_locations, item_count, cohesion, r,
                                num_clusters, cross_cohesion, rng,
                            )
                            all_results.extend(results)
                            all_confidences.extend(confidences)

                        s = _summarize(all_results, all_confidences)

                        writer.writerow([
                            vector_dim, num_locations, base_locations_per_cluster, per_cluster, num_clusters,
                            item_count, cohesion, r, cross_cohesion, n_trials,
                            round(s["mean_recall"], 4), round(s["std_recall"], 4), round(s["min_recall"], 4),
                            round(s["mean_precision"], 4),
                            round(s["mean_distinguishing"], 4) if s["mean_distinguishing"] is not None else "",
                            s["n_distinguishing"],
                            round(s["frac_failure"], 4), round(s["mean_conf"], 4), round(s["mean_match"], 4),
                        ])

                        dist_str = f"{s['mean_distinguishing']:.3f}" if s["mean_distinguishing"] is not None else "n/a"
                        print(
                            f"[{config_idx}/{total_configs}] per_cluster={per_cluster:>3} "
                            f"clusters={num_clusters} (N={item_count:>4}, locations={num_locations:>5}) "
                            f"cohesion={cohesion:.2f} r={r} "
                            f"-> active_recall={s['mean_recall']:.3f} (std={s['std_recall']:.3f}) "
                            f"distinguishing={dist_str} frac_failure={s['frac_failure']:.3f}"
                        )

        duration = time.perf_counter() - start_time
        print(f"\nSweep complete in {duration:.1f}s -> {csv_output_path}")
        write_manifest(csv_output_path, "capacity/scaled_locations_sweep", {
            "vector_dim": vector_dim, "base_locations_per_cluster": base_locations_per_cluster, "per_cluster_values": per_cluster_values, "num_clusters_values": num_clusters_values, "cohesion_values": cohesion_values, "r_values": r_values,
            "cross_cohesion": cross_cohesion, "n_trials": n_trials, "failure_threshold": failure_threshold,
            "seed": seed, "enforce_min_activation": False,
            "address_weight": sparse_weight(vector_dim, 0.03), "pattern_weight": round(vector_dim * 0.03),
        }, duration)

    return csv_output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live SDM capacity / C-vs-many experiment")
    parser.add_argument("--quick", action="store_true", help="Small grid, fast sanity check")
    parser.add_argument(
        "--cliff", action="store_true",
        help="Dense item-count sweep in the 20-50 range to pin the cohesion=0.0 collapse cliff precisely "
             "(pooled N, num_clusters in {1,4})"
    )
    parser.add_argument(
        "--percluster", action="store_true",
        help="Per-cluster k_c* correction: sweep num_clusters in {1,2,3,4,6,8}, parametrized by "
             "per-cluster membership size rather than pooled item_count. Combine with --quick for a "
             "fast sanity check first."
    )
    parser.add_argument(
        "--scaled-locations", action="store_true",
        help="Follow-up to --percluster: scales num_locations proportionally with num_clusters "
             "(base_locations_per_cluster * num_clusters) to test whether the shared hard-location "
             "pool, not cluster count, is the true constraint behind --percluster's collapse. "
             "Combine with --quick for a fast sanity check first."
    )
    args = parser.parse_args()

    if args.scaled_locations and args.quick:
        run_scaled_locations_sweep(
            base_locations_per_cluster=1000,
            per_cluster_values=(15, 20, 23, 25, 30),
            num_clusters_values=(1, 2, 4),
            cohesion_values=(0.5,),
            r_values=(56,),
            n_trials=3,
            run_description="scaled_locations_quick_check",
        )
    elif args.scaled_locations:
        run_scaled_locations_sweep(run_description="scaled_locations")
    elif args.percluster and args.quick:
        run_percluster_sweep(
            num_locations=1000,
            per_cluster_values=(15, 20, 23, 25, 30),
            num_clusters_values=(1, 2, 4),
            cohesion_values=(0.0,),
            r_values=(56,),
            n_trials=3,
            run_description="percluster_quick_check",
        )
    elif args.percluster:
        run_percluster_sweep(run_description="percluster_correction")
    elif args.quick:
        run_capacity_sweep(
            num_locations=1000,
            item_counts=(5, 20, 50, 100, 300),
            cohesion_values=(0.0, 0.9),
            r_values=(56, 58, 60),
            num_clusters_values=(1, 4),
            n_trials=8,
            run_description="quick_check",
        )
    elif args.cliff:
        # Prior grid located the cohesion=0.0 collapse somewhere between
        # N=20 (recall ~0.39) and N=50 (recall 0.00) -- this fills in
        # every step in between rather than jumping straight from one to
        # the other, at all three previously-tested r values and both
        # cluster counts (num_clusters=4 is also worth checking here
        # since it showed a DIFFERENT, distinguishing-recall-specific
        # effect at low item counts that's worth resolving at finer
        # resolution too).
        run_capacity_sweep(
            num_locations=1000,
            item_counts=(20, 25, 30, 35, 40, 45, 50),
            cohesion_values=(0.0,),
            r_values=(56, 58, 60),
            num_clusters_values=(1, 4),
            n_trials=8,
            run_description="cliff_sweep",
        )
    else:
        run_capacity_sweep(run_description="full_sweep")