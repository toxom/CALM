# backend/core/sdm/adaptive_radius.py
"""
Read-only adaptive radius SDM: r* self-organizes based on local trace
density (the Chapter 6/7 open problem). See
chapter7_field_particle_bridge_note.tex for the paper text this design
directly answers.

WRITE-TIME BEHAVIOR IS UNCHANGED from SparseDistributedMemory -- writes
still activate whichever locations fall within a single fixed
self.access_radius, exactly as before. This is a deliberate scope
decision, not an oversight: write-time-adaptive radius creates a
feedback loop (radius depends on write history, write history depends
on radius) that would invalidate every static-radius capacity/
interference result already derived and validated (k_c*, the
Interference Bound Theorem, the item_count*(num_clusters-1) pairwise
finding) -- comparing an adaptive scheme back to those results requires
write behavior to stay exactly as it was when they were derived.
Write-time adaptivity is scoped as a distinct follow-on research
direction, not folded in here.

CONFIRMED EMPIRICALLY (adaptive_radius_experiment.py, full 35-config
sweep): this scope decision has a real, measurable cost, not just a
theoretical one. Read-only adaptive radius consistently beats a FIXED
radius at the SAME write setting (r_max) -- a fair comparison, same
write footprint, only the read mechanism differs -- by a modest but
real margin in every tested configuration. But it never approaches the
recall of a memory that also WROTE at a tight radius throughout
(sweeping beta from 0.3 to 20, i.e. contracting reads to near r_min
after a single touch, barely moved the number). A loose write already
mixes different items' content into shared memory cells before any
read happens; no read-time selectivity can undo that afterward. This
is the concrete, measured reason write-time adaptivity is a genuinely
different mechanism, not just a bigger version of this one -- it is
the only way to get both the write-time interference reduction a tight
write radius provides AND the read-time noise-tolerance a loose radius
provides, and read-only adaptivity structurally cannot deliver both at
once.

MECHANISM: each hard location's OWN read-time activation threshold r_i
is a function of that location's access_counts[i] (already tracked by
SparseDistributedMemory, incremented on every write that activates it):

    r_i = r_min + (r_max - r_min) / (1 + beta * access_counts[i])

A location that's never been touched (access_counts[i]=0) uses r_max --
generous, favors recall over discrimination, since nothing nearby risks
confusion. A heavily-visited location contracts toward r_min -- tighter,
favors discrimination, since it sits in a crowded region where a loose
radius would blend unrelated content together.

r_max and r_min default to r=53 and r=51 respectively -- not arbitrary
constants, but the two empirically-characterized retrieval-mode
endpoints from the real-embedding field/particle finding: r=53 favored
aggregate/prototype recall, r=51 favored individuating recall. The
adaptive mechanism interpolates between two MEASURED behaviors rather
than inventing new constants.

Validate before trusting: run this file directly to check that
effective_radii() actually contracts near heavily-written locations and
stays near r_max near untouched ones, and that basic read/write
correctness is unaffected by the read-side change.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.append(str(Path(__file__).parent))
from memory import SparseDistributedMemory  # noqa: E402


class AdaptiveRadiusSDM(SparseDistributedMemory):
    """
    Read-only local-density-adaptive radius SDM. See module docstring
    for the mechanism and its justification.

    Constructor accepts everything SparseDistributedMemory does, plus:
        r_min, r_max: the contraction range for read-time effective
            radius. Default to the empirically-characterized r=51
            (individuation-favoring) and r=53 (aggregate-favoring)
            endpoints.
        beta: contraction rate. Higher beta means locations contract
            toward r_min faster as access_counts grows. No principled
            default yet -- see this file's __main__ validation for how
            to check a chosen beta against actual access-count
            distributions before trusting it, rather than guessing.

    self.access_radius (inherited from SparseDistributedMemory) is
    still used for WRITE-time activation, unchanged from the base class.
    """

    def __init__(self, vector_dim=1024, num_locations=1000, access_radius=56,
                 enforce_min_activation=True, r_min: float = 51, r_max: float = 53,
                 beta: float = 0.3, seed=None):
        super().__init__(vector_dim=vector_dim, num_locations=num_locations,
                          access_radius=access_radius, enforce_min_activation=enforce_min_activation,
                          seed=seed)
        if r_min > r_max:
            raise ValueError(f"r_min ({r_min}) must be <= r_max ({r_max})")
        if access_radius < r_max:
            print(f"** WARNING: access_radius ({access_radius}) < r_max ({r_max}). Writes "
                  f"activate locations up to Hamming distance {access_radius}, but reads can "
                  f"never see past r_max={r_max} -- content written at distances between "
                  f"r_max and access_radius will be systematically unreadable. Either raise "
                  f"access_radius to >= r_max, or lower r_max/r_min to match the distance "
                  f"regime access_radius was chosen for. The default r_min=51/r_max=53 are the "
                  f"real-embedding, mean-centered regime's endpoints (see sdm_chat_demo.py) -- "
                  f"they are NOT calibrated for synthetic cluster_utils patterns at "
                  f"access_radius=56, which live in a different natural-distance regime "
                  f"(mean~58, validated band r in [53,68]). Match r_min/r_max to whichever "
                  f"regime access_radius was actually chosen for.")
        self.r_min = r_min
        self.r_max = r_max
        self.beta = beta

    def effective_radii(self) -> np.ndarray:
        """Per-location read-time radius r_i, computed fresh from current
        access_counts. Exposed as its own method (not just used inside
        read()) so experiment scripts can inspect the radius field
        directly -- e.g. to plot how it settles as writes accumulate."""
        return self.r_min + (self.r_max - self.r_min) / (1.0 + self.beta * self.access_counts)

    def read(self, query_vector):
        """
        Same weighted-sum reconstruction as SparseDistributedMemory.read,
        except activation for location i uses r_i = effective_radii()[i]
        instead of a single global self.access_radius. Write() is
        inherited unchanged.
        """
        r_i = self.effective_radii()

        activated_idxs = []
        distances = []

        for i, addr in enumerate(self.addresses):
            dist = self._hamming_distance(query_vector, addr)
            if dist <= r_i[i]:
                activated_idxs.append(i)
                distances.append(dist)

        if not activated_idxs:
            return np.zeros(self.vector_dim, dtype=int), 0.0

        weights = np.array([1.0 / (1.0 + d) for d in distances])
        weights = weights / np.sum(weights)

        total = np.zeros(self.vector_dim)
        for idx, weight in zip(activated_idxs, weights):
            total += weight * self.memory[idx]

        output_vector = (total > 0).astype(int)
        confidence = np.max(np.abs(total)) if len(total) > 0 else 0.0

        self.read_stats.append({
            'activated_locations': len(activated_idxs),
            'activation_rate': len(activated_idxs) / self.num_locations,
            'confidence': confidence,
            'avg_distance': np.mean(distances) if distances else float('inf'),
            'avg_effective_radius': float(np.mean(r_i[activated_idxs])) if activated_idxs else float('nan'),
        })

        return output_vector, confidence


if __name__ == "__main__":
    # Validation: does effective_radii() actually contract near
    # heavily-written locations, and does basic recall still work
    # correctly with the read-side change? Run before trusting this on
    # a real experiment.
    import numpy as np
    sys.path.append(str(Path(__file__).parent))
    from cluster_utils import generate_clustered_patterns, generate_reference_pattern

    rng = np.random.default_rng(0)
    n, w = 1024, 31
    # NOTE: this validation uses SYNTHETIC cluster_utils patterns, which
    # live in the w=31/n=1024 regime (natural distance mean~58, validated
    # band r in [53,68]) -- NOT the real-embedding, mean-centered regime
    # r=51/r=53 endpoints are calibrated for. access_radius/r_min/r_max
    # are matched to the synthetic regime here accordingly. When actually
    # using this module on real, mean-centered embeddings (as in
    # sdm_chat_demo.py), use access_radius=53 with the class defaults
    # (r_min=51, r_max=53) instead.
    mem = AdaptiveRadiusSDM(vector_dim=n, num_locations=1000, access_radius=58,
                             enforce_min_activation=False, r_min=54, r_max=58, beta=0.3)

    print("Before any writes: effective_radii should be uniformly r_max "
          f"({mem.r_max}) everywhere, since access_counts starts at 0.")
    radii_before = mem.effective_radii()
    print(f"  min={radii_before.min():.3f}  max={radii_before.max():.3f}  "
          f"(both should equal {mem.r_max})")

    print("\nMechanism sanity check: write+read a SOLO item (nothing else in "
          "memory, so no contraction can have happened yet) -- this isolates "
          "whether the read-path change broke ordinary recall, separate from "
          "any question of how it behaves under load:")
    solo = generate_reference_pattern(n, w, rng)
    mem_solo = AdaptiveRadiusSDM(vector_dim=n, num_locations=1000, access_radius=58,
                                  enforce_min_activation=False, r_min=54, r_max=58, beta=0.3)
    mem_solo.write(solo)
    output_solo, conf_solo = mem_solo.read(solo)
    recall_solo = np.mean(solo[solo == 1] == output_solo[solo == 1])
    print(f"  active-bit recall={recall_solo:.3f}  (should be ~1.0 -- confirms the read-path "
          f"change itself is correct, isolated from any load effects)")

    print("\nWriting 10 clustered patterns (cohesion=0.3, concentrated in one "
          "region, well inside single-cluster capacity per Corollary 4.3's "
          "k_c*~=23) to build up access_counts at a subset of locations...")
    reference, members = generate_clustered_patterns(n, w, cohesion=0.3, n_members=10, rng=rng)
    for m in members:
        mem.write(m)

    radii_after = mem.effective_radii()
    touched = mem.access_counts > 0
    print(f"\nLocations touched by these writes: {touched.sum()} / {mem.num_locations}")
    print(f"  effective radius at TOUCHED locations: mean={radii_after[touched].mean():.3f}  "
          f"min={radii_after[touched].min():.3f}  max={radii_after[touched].max():.3f}")
    print(f"  effective radius at UNTOUCHED locations: mean={radii_after[~touched].mean():.3f}  "
          f"(should equal r_max={mem.r_max} exactly)")

    fresh = generate_reference_pattern(n, w, rng)

    print("\nAdaptive vs. base SDM under IDENTICAL load AND IDENTICAL patterns: "
          "does contracting radius in crowded regions actually help "
          "discrimination there, or not? Both instances write the exact same "
          "patterns (not just patterns from matching RNG seeds -- a shared rng "
          "object advancing differently between two code paths is a real way "
          "to accidentally compare different realizations and call it a fair "
          "test, which is what an earlier version of this check did by "
          "mistake). r=58 is close to the natural distance mean for this "
          "addressing scheme, so even modest prior load causes real "
          "interference for a fresh item in EITHER version; the question "
          "here is only whether adaptive does relatively better, not whether "
          "either gives 'high' recall in absolute terms.")
    from memory import SparseDistributedMemory

    adaptive_mem = AdaptiveRadiusSDM(vector_dim=n, num_locations=1000, access_radius=58,
                                      enforce_min_activation=False, r_min=54, r_max=58, beta=0.3)
    base_mem = SparseDistributedMemory(vector_dim=n, num_locations=1000, access_radius=58,
                                        enforce_min_activation=False)
    for m in members:  # same `members` and `fresh` generated once above, reused for both
        adaptive_mem.write(m)
        base_mem.write(m)
    adaptive_mem.write(fresh)
    base_mem.write(fresh)

    adaptive_output, _c1 = adaptive_mem.read(fresh)
    base_output, _c2 = base_mem.read(fresh)
    recall_adaptive = np.mean(fresh[fresh == 1] == adaptive_output[fresh == 1])
    recall_base = np.mean(fresh[fresh == 1] == base_output[fresh == 1])

    print(f"  adaptive recall={recall_adaptive:.3f}   base (non-adaptive) recall={recall_base:.3f}")
    print(f"  (both numbers are low in absolute terms -- expected at this radius/load per "
          f"Corollary 4.3's own capacity theory. The comparison, not the absolute value, is "
          f"the point of this check. A single (per_cluster, cohesion, r) point isn't enough "
          f"to draw a real conclusion either way -- this is a sanity check that the mechanism "
          f"runs correctly end-to-end, not the actual adaptive-radius experiment.)")