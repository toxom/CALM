# backend/utils/boundary_refine.py
"""
Fine-resolution phase-boundary sweep for a single vector dimension.

The multi-scale sweep (SDMPreMark.py mode 7) picks r_values at
mean +/- k*std for integer k in [-4..4]. That's fine at n=1024/2048, where
std is large enough that adjacent k-steps land on different integers. At
n=512, std ~= 1.25, so consecutive k-steps can round to adjacent integers
anyway, but the actual stable->blending->contamination transition can still
fall BETWEEN two of those sparse points (confirmed: at n=512, r=27 is
stable at intra=0.047, r=28 is already contamination at intra=0.353 --
the blending window, if it exists here, sits in the r=27..28 gap that the
k-step grid never samples).

This script instead sweeps every consecutive integer r in a window around
the mean, so no transition can be skipped due to grid spacing.

Usage:
    python boundary_refine.py                # defaults to n=512
    python boundary_refine.py 512
    python boundary_refine.py 2048
"""

import csv
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from SDMPreMark import get_csv_output_path  # noqa: E402  (reuse existing convention)


def run_boundary_refinement_sweep(
    vector_dim: int = 512,
    cohesion_values=None,
    cross_cohesion_values=None,
    window_std: float = 3.0,
    samples_per_point: int = 20000,
):
    """
    Sweep every consecutive integer r within +/- window_std standard
    deviations of the mean address-pattern distance at this vector_dim,
    so the stable/blending/contamination boundary can't be skipped by
    grid spacing the way the sparse k*std sampling can at small n.
    """
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return

    w = round(vector_dim * 0.03)
    cohesion_values = cohesion_values or [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0]
    cross_cohesion_values = cross_cohesion_values or [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]

    mean_dist, std_dist = sdm_core.address_distance_mean_std(n=vector_dim, w_addr=w, w_pattern=w)
    r_low = max(1, round(mean_dist - window_std * std_dist))
    r_high = round(mean_dist + window_std * std_dist)
    r_values = list(range(r_low, r_high + 1))  # every integer, no gaps

    total_configs = len(cohesion_values) * len(cross_cohesion_values) * len(r_values)
    print(f"n={vector_dim}, w={w}: mean_dist={mean_dist:.2f}, std_dist={std_dist:.3f}")
    print(f"r_values (dense, every integer): {r_values} ({total_configs} grid points)")

    csv_output_path = get_csv_output_path("boundary_refine", f"n{vector_dim}_dense")

    start_time = time.perf_counter()
    points = sdm_core.run_phase_sweep(
        n=vector_dim,
        w_data=w,
        w_addr=w,
        cohesion_values=cohesion_values,
        cross_cohesion_values=cross_cohesion_values,
        r_values=r_values,
        samples_per_point=samples_per_point,
    )
    duration = time.perf_counter() - start_time
    print(f"Sweep complete in {duration:.1f}s ({total_configs} points)")

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["vector_dim", "w_data", "w_addr", "cohesion", "cross_cohesion", "r",
             "intra_overlap", "cross_overlap", "regime"]
        )
        for p in points:
            writer.writerow([
                vector_dim, w, w, p["cohesion"], p["cross_cohesion"], p["r"],
                p["intra_overlap"], p["cross_overlap"], p["regime"],
            ])

    regime_counts = {}
    for p in points:
        regime_counts[p["regime"]] = regime_counts.get(p["regime"], 0) + 1
    print(f"Regime distribution: {regime_counts}")

    # Highlight the transition at cohesion=0.0, cross_cohesion=0.0 specifically,
    # since that's the slice the earlier sparse sweep showed skipping blending.
    baseline = [p for p in points if p["cohesion"] == 0.0 and p["cross_cohesion"] == 0.0]
    baseline.sort(key=lambda p: p["r"])
    if baseline:
        print("\ncohesion=0.0, cross_cohesion=0.0 transition (dense r):")
        prev_regime = None
        for p in baseline:
            marker = "  <-- regime change" if p["regime"] != prev_regime else ""
            print(f"  r={p['r']:>4}  intra={p['intra_overlap']:.4f}  regime={p['regime']}{marker}")
            prev_regime = p["regime"]

    print(f"\nOutput: {csv_output_path}")
    return points


if __name__ == "__main__":
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    run_boundary_refinement_sweep(vector_dim=dim)