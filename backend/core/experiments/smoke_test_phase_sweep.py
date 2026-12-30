"""
backend/core/experiments/smoke_test_phase_sweep.py

Tiny end-to-end check of sdm_core.run_phase_sweep on the new cohesion-based
API, before running the full grid. Confirms: it runs without error, regime
labels look sane (stable near cohesion=0, contamination near
cross_cohesion=1), and overlap values move in the expected direction as
cohesion increases.

Usage:
    cd backend
    python -m core.experiments.smoke_test_phase_sweep
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))


def run_smoke_test():
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return

    vector_dim = 1024
    w_data = round(vector_dim * 0.03)
    w_addr = round(vector_dim * 0.03)

    # Compute r_values from the ACTUAL distance distribution instead of
    # guessing — the fixed-weight distance distribution concentrates far
    # more tightly (std of a few units) than earlier estimates assumed, so
    # a blind r range reliably misses the meaningful transition band
    # entirely (this is exactly the bug the previous smoke-test run caught:
    # r=20 gave intra_overlap=0.0 even at cohesion=1.0/identical patterns,
    # and r=90 saturated to 1.0 regardless of cohesion — both were outside
    # the true activation regime, not real measurements).
    mean_dist, std_dist = sdm_core.address_distance_mean_std(n=vector_dim, w_addr=w_addr, w_pattern=w_data)
    print(f"Address distance distribution: mean={mean_dist:.2f}, std={std_dist:.2f}")
    r_values = sorted({round(mean_dist + k * std_dist) for k in [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]})
    r_values = [r for r in r_values if r > 0]
    print(f"Computed r_values (mean ± 3 std): {r_values}\n")

    points = sdm_core.run_phase_sweep(
        n=vector_dim,
        w_data=w_data,
        w_addr=w_addr,
        cohesion_values=[0.0, 0.5, 1.0],
        cross_cohesion_values=[0.0, 0.2, 0.5],
        r_values=r_values,
        samples_per_point=5000,  # small for speed; production sweep uses 20000
    )

    print(f"{len(points)} points returned\n")
    print(f"{'cohesion':>9} {'cross_coh':>10} {'r':>4} {'intra':>8} {'cross':>8} {'regime':>17}")
    print("-" * 62)
    for p in sorted(points, key=lambda x: (x["cohesion"], x["cross_cohesion"], x["r"])):
        print(
            f"{p['cohesion']:>9.2f} {p['cross_cohesion']:>10.2f} {p['r']:>4} "
            f"{p['intra_overlap']:>8.4f} {p['cross_overlap']:>8.4f} {p['regime']:>17}"
        )

    # Sanity checks, not hard assertions — print warnings if violated.
    checks_passed = True

    # (0) The self-overlap sanity check: cohesion=1.0 means x=y exactly, so
    #     intra_overlap must never be a "measured" 0.0 — either a real
    #     positive value, or -1.0/"insufficient_data" (honest "no data"),
    #     never a fabricated zero.
    for p in points:
        if p["cohesion"] == 1.0 and p["intra_overlap"] == 0.0:
            print(f"⚠️  cohesion=1.0 (identical patterns) shows intra_overlap=0.0 at r={p['r']} — "
                  f"should be a real positive value or 'insufficient_data', never a measured zero.")
            checks_passed = False

    # (1) Among points with real data (not insufficient_data), intra_overlap
    #     should not decrease as cohesion increases, at the same r.
    for r in r_values:
        by_cohesion = {
            p["cohesion"]: p["intra_overlap"]
            for p in points
            if p["r"] == r and p["cross_cohesion"] == 0.0 and p["regime"] != "insufficient_data"
        }
        vals = [by_cohesion[c] for c in sorted(by_cohesion)]
        if vals != sorted(vals):
            print(f"⚠️  intra_overlap not monotonic in cohesion at r={r}: {vals}")
            checks_passed = False

    # (2) Among points with real data, cross_overlap should not decrease as
    #     cross_cohesion increases, at the same r.
    for r in r_values:
        candidates = [
            p for p in points
            if p["r"] == r and p["cohesion"] == 0.0 and p["regime"] != "insufficient_data"
        ]
        by_cc = {p["cross_cohesion"]: p["cross_overlap"] for p in candidates}
        vals = [by_cc[c] for c in sorted(by_cc)]
        if vals != sorted(vals):
            print(f"⚠️  cross_overlap not monotonic in cross_cohesion at r={r}: {vals}")
            checks_passed = False

    n_insufficient = sum(1 for p in points if p["regime"] == "insufficient_data")
    if n_insufficient > 0:
        print(f"\nNote: {n_insufficient}/{len(points)} points came back 'insufficient_data' — "
              f"r too far from the natural distance scale for {5000} samples to observe activation. "
              f"Expected at the extreme ends of the computed r range; increase samples_per_point "
              f"for those specific r values if you need them covered.")

    print()
    if checks_passed:
        print("✅ Smoke test passed: overlap values move in the expected direction,")
        print("and no measurement was silently fabricated as a zero.")
        print("Safe to proceed to the full sweep.")
    else:
        print("⚠️  One or more sanity checks failed — inspect before running the full sweep.")


if __name__ == "__main__":
    run_smoke_test()