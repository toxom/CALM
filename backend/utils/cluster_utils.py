from typing import List, Optional, Tuple

import numpy as np


def generate_reference_pattern(vector_dim: int, w: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    pattern = np.zeros(vector_dim, dtype=int)
    if w > 0:
        idx = rng.choice(vector_dim, size=w, replace=False)
        pattern[idx] = 1
    return pattern


def generate_clustered_patterns(
    vector_dim: int,
    w: int,
    cohesion: float,
    n_members: int,
    reference: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    rng = rng or np.random.default_rng()
    if reference is None:
        reference = generate_reference_pattern(vector_dim, w, rng)

    ref_active = np.flatnonzero(reference)
    ref_inactive = np.flatnonzero(reference == 0)

    n_shared = int(round(np.clip(cohesion, 0.0, 1.0) * w))
    n_shared = min(n_shared, w, len(ref_active))
    n_new = w - n_shared
    n_new = min(n_new, len(ref_inactive))

    members = []
    for _ in range(n_members):
        member = np.zeros(vector_dim, dtype=int)
        if n_shared > 0:
            shared_idx = rng.choice(ref_active, size=n_shared, replace=False)
            member[shared_idx] = 1
        if n_new > 0:
            new_idx = rng.choice(ref_inactive, size=n_new, replace=False)
            member[new_idx] = 1
        members.append(member)

    return reference, members


def generate_cluster_reference_pair(
    vector_dim: int,
    w: int,
    cross_cohesion: float,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng()
    ref_a = generate_reference_pattern(vector_dim, w, rng)
    _, (ref_b,) = generate_clustered_patterns(vector_dim, w, cross_cohesion, 1, reference=ref_a, rng=rng)
    return ref_a, ref_b


def empirical_cohesion(a: np.ndarray, b: np.ndarray, w: int) -> float:
    if w == 0:
        return 0.0
    shared = int(np.sum((a == 1) & (b == 1)))
    return shared / w


# ---------------------------------------------------------------------
# Ternary ({-1, 0, +1}) cluster-pattern generation, for the analogical /
# blending-as-feature retrieval experiment (mode 10), which needs
# ternary_memory.py's signed representation to express
# pattern_A - pattern_B + pattern_C style composition -- something
# binary patterns can't represent.
#
# Design choice: a "shared" position between a member and its cluster
# reference keeps the REFERENCE'S OWN SIGN, not just the same position
# with a fresh random sign. This is deliberate -- cohesion here is
# meant to represent genuine agreement/shared content (the same
# semantic feature, present the same way), not merely "these two
# patterns happen to both be nonzero at position i but disagree about
# its sign," which would represent contradiction, not shared structure.
# ---------------------------------------------------------------------

def generate_ternary_reference_pattern(vector_dim: int, w: int,
                                        rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """A single fixed-weight ternary reference pattern (w nonzero positions
    out of vector_dim, each independently +1 or -1), matching
    TernarySparseDistributedMemory's own address-generation scheme."""
    rng = rng or np.random.default_rng()
    pattern = np.zeros(vector_dim, dtype=int)
    if w > 0:
        idx = rng.choice(vector_dim, size=w, replace=False)
        values = rng.choice([-1, 1], size=w)
        pattern[idx] = values
    return pattern


def generate_ternary_clustered_patterns(
    vector_dim: int,
    w: int,
    cohesion: float,
    n_members: int,
    reference: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Ternary analogue of generate_clustered_patterns. Each member shares a
    `cohesion` fraction of its w nonzero positions with the reference,
    KEEPING THE REFERENCE'S SIGN at those shared positions (same value,
    not just same position -- see module note above for why). The
    remaining positions are drawn fresh from the reference's zero
    positions, with independently random sign.

    cohesion=1.0 -> every member is an exact copy of the reference.
    cohesion=0.0 -> members share nothing with the reference; statistically
    equivalent to independently drawn fixed-weight ternary patterns.
    """
    rng = rng or np.random.default_rng()
    if reference is None:
        reference = generate_ternary_reference_pattern(vector_dim, w, rng)

    ref_active = np.flatnonzero(reference)  # positions with either +1 or -1
    ref_inactive = np.flatnonzero(reference == 0)

    n_shared = int(round(np.clip(cohesion, 0.0, 1.0) * w))
    n_shared = min(n_shared, w, len(ref_active))
    n_new = w - n_shared
    n_new = min(n_new, len(ref_inactive))

    members = []
    for _ in range(n_members):
        member = np.zeros(vector_dim, dtype=int)
        if n_shared > 0:
            shared_idx = rng.choice(ref_active, size=n_shared, replace=False)
            member[shared_idx] = reference[shared_idx]  # same value, not just same position
        if n_new > 0:
            new_idx = rng.choice(ref_inactive, size=n_new, replace=False)
            member[new_idx] = rng.choice([-1, 1], size=n_new)
        members.append(member)

    return reference, members


def generate_ternary_cluster_reference_pair(
    vector_dim: int,
    w: int,
    cross_cohesion: float,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ternary analogue of generate_cluster_reference_pair -- two cluster
    references A and B, where B shares a `cross_cohesion` fraction of its
    w nonzero positions with A, at A's own sign."""
    rng = rng or np.random.default_rng()
    ref_a = generate_ternary_reference_pattern(vector_dim, w, rng)
    _, (ref_b,) = generate_ternary_clustered_patterns(vector_dim, w, cross_cohesion, 1, reference=ref_a, rng=rng)
    return ref_a, ref_b


def empirical_ternary_cohesion(a: np.ndarray, b: np.ndarray, w: int) -> float:
    """Measured shared-VALUE fraction (same position AND same sign)
    between two fixed-weight ternary patterns -- the ternary analogue of
    empirical_cohesion. Reports agreement, not mere position overlap;
    see empirical_ternary_position_overlap for the position-only variant
    (useful for diagnosing whether a low agreement score is coming from
    disjoint positions or from sign disagreement at shared positions)."""
    if w == 0:
        return 0.0
    agree = int(np.sum((a != 0) & (a == b)))
    return agree / w


def empirical_ternary_position_overlap(a: np.ndarray, b: np.ndarray, w: int) -> float:
    """Measured shared-POSITION fraction (nonzero in both, regardless of
    sign) -- diagnostic companion to empirical_ternary_cohesion."""
    if w == 0:
        return 0.0
    both_active = int(np.sum((a != 0) & (b != 0)))
    return both_active / w


if __name__ == "__main__":
    # Validation: does empirical_cohesion on generated members match the
    # requested cohesion, for both binary and ternary generators? Run
    # this before trusting any downstream experiment built on this
    # module.
    rng = np.random.default_rng(0)
    vector_dim, w = 1024, 31
    n_members = 200

    print("=== BINARY ===")
    print("Intra-cluster cohesion check (reference vs. members):")
    for target in [0.0, 0.2, 0.5, 0.8, 1.0]:
        reference, members = generate_clustered_patterns(vector_dim, w, target, n_members, rng=rng)
        measured = np.mean([empirical_cohesion(reference, m, w) for m in members])
        print(f"  target={target:.2f}  measured_mean={measured:.4f}  n_members={n_members}")

    print("\nCross-cluster cohesion check (reference A vs. reference B):")
    for target in [0.0, 0.05, 0.2, 0.5, 1.0]:
        measured_vals = []
        for _ in range(50):
            ref_a, ref_b = generate_cluster_reference_pair(vector_dim, w, target, rng=rng)
            measured_vals.append(empirical_cohesion(ref_a, ref_b, w))
        print(f"  target={target:.2f}  measured_mean={np.mean(measured_vals):.4f}  (n=50 pairs)")

    print("\n=== TERNARY ===")
    print("Intra-cluster cohesion check (reference vs. members, sign-aware):")
    for target in [0.0, 0.2, 0.5, 0.8, 1.0]:
        reference, members = generate_ternary_clustered_patterns(vector_dim, w, target, n_members, rng=rng)
        measured_cohesion = np.mean([empirical_ternary_cohesion(reference, m, w) for m in members])
        measured_position = np.mean([empirical_ternary_position_overlap(reference, m, w) for m in members])
        print(f"  target={target:.2f}  measured_cohesion(sign-aware)={measured_cohesion:.4f}  "
              f"measured_position_overlap={measured_position:.4f}  n_members={n_members}")
        # At cohesion>0, position overlap should equal cohesion exactly (shared
        # positions are drawn deterministically as n_shared = round(cohesion*w)),
        # while sign-aware cohesion should match it too since shared positions
        # copy the reference's own sign verbatim -- these two numbers matching
        # is the check that "shared means same value," not just "same position."

    print("\nCross-cluster cohesion check (reference A vs. reference B, sign-aware):")
    for target in [0.0, 0.05, 0.2, 0.5, 1.0]:
        measured_vals = []
        for _ in range(50):
            ref_a, ref_b = generate_ternary_cluster_reference_pair(vector_dim, w, target, rng=rng)
            measured_vals.append(empirical_ternary_cohesion(ref_a, ref_b, w))
        print(f"  target={target:.2f}  measured_mean={np.mean(measured_vals):.4f}  (n=50 pairs)")

    print("\nDisjointness check at cohesion=0.0 (new bits are deliberately drawn from the "
          "reference's INACTIVE positions, so overlap should be EXACTLY 0, not merely low -- "
          "same construction as the binary generator):")
    reference, members = generate_ternary_clustered_patterns(vector_dim, w, 0.0, n_members, rng=rng)
    position_overlaps = [empirical_ternary_position_overlap(reference, m, w) for m in members]
    print(f"  mean position overlap at cohesion=0.0: {np.mean(position_overlaps):.4f} (expected exactly 0.0)")