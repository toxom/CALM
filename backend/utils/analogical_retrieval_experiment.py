# backend/utils/analogical_retrieval_experiment.py
"""
Analogical / blending-as-feature retrieval experiment (mode 10).

Tests whether TernarySparseDistributedMemory (ternary_memory.py) can
support A - B + C style compositional queries -- e.g. "king - man +
woman ~= queen" -- something binary patterns can't express (no
subtraction/negation), which is the reason this experiment needed the
ternary infrastructure (ternary_memory.py recalibration,
generate_ternary_clustered_patterns in cluster_utils.py) built earlier
before it could be attempted.

VERIFIABLE ANALOGY CONSTRUCTION: rather than relying on real semantic
embeddings (where "queen" would need to be independently verified as
the right answer), this builds a synthetic analogy with an exact,
checkable ground truth. The vector_dim is split into two DISJOINT
position pools -- "concept" and "attribute" -- and each of four related
items is built as concept-component (+) attribute-component on its own
disjoint sub-range:

    king  = concept_royal  (+) attribute_male
    man   = concept_common (+) attribute_male
    woman = concept_common (+) attribute_female
    queen = concept_royal  (+) attribute_female   <- the ground truth

Because concept and attribute live on disjoint positions, the algebra
cancels exactly at the reference level:
    king - man + woman
  = (royal + male) - (common + male) + (common + female)
  = royal + female                                = queen
This gives a real, checkable target rather than an assumed one.

MAGNITUDE-AWARE COMBINATION: king, man, woman are each NOISY member
instances of their reference (not the exact reference pattern), so the
raw elementwise combination king - man + woman does not cancel
perfectly -- individual noisy bits create raw sums of magnitude 2 or 3
at some positions (both/all three terms agreeing) alongside magnitude-1
positions (only one term nonzero there). Design decision: magnitude is
treated as a confidence signal, not discarded -- the combined query's
w active positions are the w positions with the LARGEST |raw sum|, not
an arbitrary tie-broken selection among all nonzero-sum positions. This
prioritizes doubly/triply-confirmed positions over single-vote ones,
consistent with how this codebase treats other magnitude signals
(active-bit recall over full-vector match_ratio, per-position
reliability, access-count-driven adaptive radius) rather than
collapsing them.

TEST: write king/man/woman/queen member instances plus N distractor
items (unrelated random combined patterns) into a
TernarySparseDistributedMemory, form the combined query from
king/man/woman, read it back, and check whether the nearest CANDIDATE
(queen or a distractor, by ternary distance) is actually queen -- not
whether the raw output matches queen exactly, since exact match isn't
the realistic bar (matches how retrieval is scored throughout this
codebase's other experiments: nearest-candidate identification, not
bitwise equality).

Usage:
    python analogical_retrieval_experiment.py --quick
    python analogical_retrieval_experiment.py
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from SDMPreMark import get_csv_output_path  # noqa: E402
from core.sdm.ternary_memory import TernarySparseDistributedMemory  # noqa: E402
from core.sdm.cluster_utils import (  # noqa: E402
    generate_ternary_reference_pattern,
    generate_ternary_clustered_patterns,
)


def generate_pooled_reference(vector_dim: int, w: int, position_pool: np.ndarray,
                               rng: np.random.Generator) -> np.ndarray:
    """A fixed-weight ternary reference pattern restricted to drawing its w
    active positions only from `position_pool` (not the full vector_dim) --
    used to keep "concept" and "attribute" components on disjoint position
    ranges so their combination cancels algebraically as designed above."""
    pattern = np.zeros(vector_dim, dtype=int)
    idx = rng.choice(position_pool, size=w, replace=False)
    values = rng.choice([-1, 1], size=w)
    pattern[idx] = values
    return pattern


def combine_ternary_query(a: np.ndarray, b: np.ndarray, c: np.ndarray, w: int) -> np.ndarray:
    """
    Combines three ternary vectors as a - b + c, keeping the w positions
    with the LARGEST |raw sum| (magnitude-aware: a position where two or
    three terms agree is treated as more confident than one where only a
    single term is nonzero), sign taken from the raw sum at each kept
    position. See module docstring for the design rationale.
    """
    raw = a.astype(int) - b.astype(int) + c.astype(int)
    magnitude = np.abs(raw)
    top_idx = np.argpartition(magnitude, -w)[-w:]
    # exclude any zero-magnitude positions that might get swept in if
    # fewer than w positions have nonzero raw sum
    top_idx = top_idx[magnitude[top_idx] > 0]
    query = np.zeros(len(raw), dtype=int)
    query[top_idx] = np.sign(raw[top_idx])
    return query


def build_analogy_family(vector_dim: int, w_concept: int, w_attribute: int, cohesion: float,
                          n_distractors: int, rng: np.random.Generator):
    """
    Builds one king/man/woman/queen analogy quadruple (noisy member
    instances, not exact references) plus n_distractors unrelated items.
    Returns (king, man, woman, queen, distractors, queen_reference) --
    queen_reference is the EXACT algebraic target, kept separate from
    queen (queen's own noisy stored instance) so the experiment can
    check retrieval against the realistic stored item, not the
    idealized reference.
    """
    concept_pool = np.arange(0, vector_dim // 2)
    attribute_pool = np.arange(vector_dim // 2, vector_dim)

    concept_royal = generate_pooled_reference(vector_dim, w_concept, concept_pool, rng)
    concept_common = generate_pooled_reference(vector_dim, w_concept, concept_pool, rng)
    attribute_male = generate_pooled_reference(vector_dim, w_attribute, attribute_pool, rng)
    attribute_female = generate_pooled_reference(vector_dim, w_attribute, attribute_pool, rng)

    king_ref = concept_royal + attribute_male
    man_ref = concept_common + attribute_male
    woman_ref = concept_common + attribute_female
    queen_ref = concept_royal + attribute_female

    w_total = w_concept + w_attribute
    _, (king,) = generate_ternary_clustered_patterns(vector_dim, w_total, cohesion, 1,
                                                       reference=king_ref, rng=rng)
    _, (man,) = generate_ternary_clustered_patterns(vector_dim, w_total, cohesion, 1,
                                                      reference=man_ref, rng=rng)
    _, (woman,) = generate_ternary_clustered_patterns(vector_dim, w_total, cohesion, 1,
                                                        reference=woman_ref, rng=rng)
    _, (queen,) = generate_ternary_clustered_patterns(vector_dim, w_total, cohesion, 1,
                                                        reference=queen_ref, rng=rng)

    distractors = generate_correlated_distractors(vector_dim, w_concept, w_attribute,
                                                    n_distractors, cohesion, rng)

    return king, man, woman, queen, distractors, queen_ref


def active_position_match_score(output: np.ndarray, candidate: np.ndarray) -> float:
    """
    Fraction of the CANDIDATE's own active positions where output agrees
    in sign. Replaces full-vector ternary_distance for candidate scoring
    -- confirmed necessary by a null-baseline check (random, unrelated
    query still "won" against distractors 20-27% of the time under
    full-vector distance, vs. the correct ~9% chance level, because
    read() output is dense/noisy (hundreds of nonzero positions, far
    denser than the true w=31 sparsity) and full-vector distance is
    dominated by background mismatch rather than genuine signal at the
    positions that actually matter -- the same category of bug as
    radius_optimizer.py's original MATCH_RATIO issue, recurring here in
    ternary form. Score candidates by what matters (their own active
    positions), not by everything.
    """
    active_idx = np.flatnonzero(candidate)
    if len(active_idx) == 0:
        return 0.0
    return float(np.mean(output[active_idx] == candidate[active_idx]))


def generate_correlated_distractor_family(vector_dim: int, w_concept: int, w_attribute: int,
                                           cohesion: float, rng: np.random.Generator) -> List[np.ndarray]:
    """
    A 4-member distractor group built with EXACTLY the same fully-connected
    correlation structure as the real king/man/woman/queen family (each
    member shares a concept or attribute component with two others), just
    using fresh random concept/attribute references instead of
    royal/common/male/female. A first attempt at fixing the null-baseline
    confound used simple PAIRS (each distractor sharing with only one
    sibling) and still left the null baseline elevated (0.225 vs. the
    correct ~0.091 chance level) -- the real family's density of internal
    correlation is higher than pairs (every member correlates with two
    others, not one), so distractors need matching density, not just
    matching correlation in general.
    """
    concept_pool = np.arange(0, vector_dim // 2)
    attribute_pool = np.arange(vector_dim // 2, vector_dim)
    w_total = w_concept + w_attribute

    concept_a = generate_pooled_reference(vector_dim, w_concept, concept_pool, rng)
    concept_b = generate_pooled_reference(vector_dim, w_concept, concept_pool, rng)
    attribute_a = generate_pooled_reference(vector_dim, w_attribute, attribute_pool, rng)
    attribute_b = generate_pooled_reference(vector_dim, w_attribute, attribute_pool, rng)

    refs = [concept_a + attribute_a, concept_b + attribute_a,
            concept_b + attribute_b, concept_a + attribute_b]
    members = []
    for ref in refs:
        _, (m,) = generate_ternary_clustered_patterns(vector_dim, w_total, cohesion, 1,
                                                        reference=ref, rng=rng)
        members.append(m)
    return members


def generate_correlated_distractors(vector_dim: int, w_concept: int, w_attribute: int,
                                     n_distractors: int, cohesion: float,
                                     rng: np.random.Generator) -> List[np.ndarray]:
    """Builds enough 4-member correlated distractor families (see
    generate_correlated_distractor_family) to cover n_distractors,
    trimming to the exact count requested."""
    distractors = []
    while len(distractors) < n_distractors:
        distractors.extend(generate_correlated_distractor_family(
            vector_dim, w_concept, w_attribute, cohesion, rng,
        ))
    return distractors[:n_distractors]


def ternary_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


def run_trial(vector_dim: int, w_concept: int, w_attribute: int, cohesion: float,
              n_distractors: int, num_locations: int, r: int, rng: np.random.Generator) -> bool:
    """One trial: build a fresh analogy family, write everything into a
    fresh SDM, query with the combined vector, and check whether the
    nearest candidate (by ternary distance) among {queen, distractors}
    is actually queen. Returns True on correct retrieval.

    KNOWN UNRESOLVED ISSUE, confirmed by a null-baseline check (querying
    with a RANDOM, unrelated pattern instead of the real king-man+woman
    combination): even after fixing two confirmed bugs --
    (1) candidate scoring originally used full-vector ternary_distance,
    dominated by background noise in a dense/noisy read() output rather
    than genuine signal (fixed: active_position_match_score scores only
    each candidate's own active positions); (2) tied scores were
    resolved by Python's max() taking the first list entry, and queen
    was always listed first, giving a deterministic, not random, tie
    winner -- confirmed to fully explain a spurious 100% "null baseline"
    at radii where read() returns an all-zero output (a complete tie
    across every candidate) -- a smaller elevated null-baseline result
    persists at r=58 specifically (~0.25 vs. the correct ~0.09 chance
    level) even with both fixes applied and proper randomized
    tie-breaking. Candidate hypotheses tested and RULED OUT: distractor
    correlation density mismatch (fixed to match the family's structure
    exactly; baseline dropped but did not reach chance), write strength/
    saturation (strength=1 vs 3 made negligible difference). The cause
    of this residual elevation is NOT YET CONFIRMED. Accuracy numbers
    from this script should not be trusted as clean evidence of
    A-B+C retrieval working until this is resolved -- treat results as
    provisional and re-run the null baseline check (see this file's
    history / session notes) before citing any accuracy figure.
    """
    king, man, woman, queen, distractors, _queen_ref = build_analogy_family(
        vector_dim, w_concept, w_attribute, cohesion, n_distractors, rng,
    )
    w_total = w_concept + w_attribute

    mem = TernarySparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations,
                                          access_radius=r, target_sparsity=w_total / vector_dim)
    for pattern in [king, man, woman, queen] + distractors:
        mem.write(pattern, strength=3)

    query = combine_ternary_query(king, man, woman, w_total)
    output, _confidence = mem.read(query)

    candidates = [("queen", queen)] + [(f"distractor_{i}", d) for i, d in enumerate(distractors)]
    order = rng.permutation(len(candidates))
    shuffled = [candidates[i] for i in order]
    scores = [(name, active_position_match_score(output, cand)) for name, cand in shuffled]
    best_score = max(s for _, s in scores)
    tied = [name for name, s in scores if s == best_score]
    nearest_name = tied[rng.integers(len(tied))] if len(tied) > 1 else tied[0]

    return nearest_name == "queen"


def run_sweep(
    vector_dim=1024,
    w_concept=16,
    w_attribute=15,
    cohesion_values=(0.5, 0.7, 0.9, 1.0),
    distractor_counts=(2, 5, 10, 20),
    num_locations=1000,
    r=58,
    n_trials=30,
    seed=0,
    run_description="analogical_sweep",
):
    rng = np.random.default_rng(seed)
    total_configs = len(cohesion_values) * len(distractor_counts)
    print(f"Analogical retrieval experiment: {total_configs} configs x {n_trials} trials each")
    print(f"vector_dim={vector_dim}, w_concept={w_concept}, w_attribute={w_attribute}, "
          f"num_locations={num_locations}, r={r}")

    csv_output_path = get_csv_output_path("analogical_retrieval", run_description)

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "w_concept", "w_attribute", "cohesion", "n_distractors",
            "num_locations", "r", "n_trials", "accuracy",
        ])

        config_idx = 0
        start_time = time.perf_counter()
        for cohesion in cohesion_values:
            for n_distractors in distractor_counts:
                config_idx += 1
                correct = 0
                for _ in range(n_trials):
                    if run_trial(vector_dim, w_concept, w_attribute, cohesion, n_distractors,
                                 num_locations, r, rng):
                        correct += 1
                accuracy = correct / n_trials

                writer.writerow([
                    vector_dim, w_concept, w_attribute, cohesion, n_distractors,
                    num_locations, r, n_trials, round(accuracy, 4),
                ])
                print(f"[{config_idx}/{total_configs}] cohesion={cohesion:.2f} "
                      f"n_distractors={n_distractors:>3} -> accuracy={accuracy:.3f}")

        duration = time.perf_counter() - start_time
        print(f"\nSweep complete in {duration:.1f}s -> {csv_output_path}")

    return csv_output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analogical/blending retrieval experiment (mode 10)")
    parser.add_argument("--quick", action="store_true", help="Small grid, fast sanity check")
    parser.add_argument("--cohesion-values", type=float, nargs="+", default=[0.5, 0.7, 0.9, 1.0])
    parser.add_argument("--distractor-counts", type=int, nargs="+", default=[2, 5, 10, 20])
    parser.add_argument("--r", type=int, default=58)
    parser.add_argument("--n-trials", type=int, default=30)
    args = parser.parse_args()

    if args.quick:
        run_sweep(
            cohesion_values=(0.7, 1.0),
            distractor_counts=(2, 10),
            r=args.r,
            n_trials=10,
            run_description="quick_check",
        )
    else:
        run_sweep(
            cohesion_values=tuple(args.cohesion_values),
            distractor_counts=tuple(args.distractor_counts),
            r=args.r,
            n_trials=args.n_trials,
            run_description="full_sweep",
        )