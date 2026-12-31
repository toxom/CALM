# backend/utils/real_embedding_validation.py
"""
Real-embedding validation experiment.

Everything in capacity_experiment.py so far -- the k_c* boundary, the
Interference Bound Theorem, the prototype/individuation split -- was
validated against SYNTHETIC clustered patterns from cluster_utils.py,
where cohesion gamma_c is a knob you set directly. This script asks the
next question: does that same math hold when cohesion isn't a knob but
an emergent property of real semantic embeddings?

Pipeline:
  1. Take named groups of real text (paraphrase-like sentences within a
     group, semantically unrelated across groups).
  2. Fetch real embeddings for each text via Ollama (encoder.py's
     fetch_ollama_embedding), or synthesize stand-in embeddings for an
     offline pipeline check (--offline-check) when no server is
     reachable.
  3. Encode every embedding into a fixed-cardinality (w=31 of n=1024)
     binary pattern with a SINGLE shared RandomProjectionEncoder (the
     projection matrix must be identical across all texts in a run --
     see encoder.py's docstring for why).
  4. Define each group's reference pattern as the encoding of that
     group's embedding CENTROID (mean embedding, encoded same as any
     other embedding) -- the real-embedding analogue of
     cluster_utils.generate_clustered_patterns' explicit reference
     pattern.
  5. Measure each member's empirical cohesion to its group's reference
     (shared_bit_fraction from encoder.py -- identical metric used
     throughout cluster_utils.py and the R3 paper's Section 3.2), so the
     measured gamma_c for real data is directly comparable to the
     synthetic sweeps.
  6. Write every member pattern into a SparseDistributedMemory and
     measure recall via capacity_experiment.py's compute_recall_metrics
     (same active_bit_recall / distinguishing_recall / precision
     definitions -- reused, not reimplemented, so real and synthetic
     results are directly comparable numbers, not just similar-looking
     ones).

Usage:
    python real_embedding_validation.py --offline-check
        Synthesizes stand-in embeddings (no server needed) to validate
        the SCRIPT itself runs correctly end-to-end. Run this first.

    python real_embedding_validation.py --host http://100.x.x.x:11434
        Fetches real embeddings from qwen2.5:7b at the given Ollama
        host (point this at the Tailscale ThinkPad address) and runs
        the real validation.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402
from core.sdm.memory import SparseDistributedMemory, child_rng  # noqa: E402
from core.sdm.encoder import (  # noqa: E402
    RandomProjectionEncoder,
    fetch_ollama_embedding,
    shared_bit_fraction,
    cosine_similarity,
    mean_center,
)
from capacity_experiment import compute_recall_metrics, _summarize  # noqa: E402


# ---------------------------------------------------------------------
# Default text clusters. Swap these for whatever real semantic groups
# you want to validate against -- paraphrase-like sentences within a
# group, unrelated topics across groups. Kept small by default since
# each text costs one real Ollama call.
# ---------------------------------------------------------------------
DEFAULT_TEXT_CLUSTERS: Dict[str, List[str]] = {
    "cats": [
        "The cat curled up and fell asleep on the windowsill.",
        "My cat loves chasing the red laser dot around the room.",
        "She adopted a stray kitten from the shelter last week.",
        "The tabby cat knocked a glass off the kitchen counter.",
        "Our cat only eats wet food, never dry kibble.",
    ],
    "finance": [
        "The central bank raised interest rates by half a percent.",
        "Quarterly earnings beat analyst expectations by a wide margin.",
        "The stock market dropped sharply after the inflation report.",
        "She diversified her portfolio across bonds and index funds.",
        "The startup raised a Series B round at a higher valuation.",
    ],
    "weather": [
        "A cold front is expected to move through the region tonight.",
        "Heavy rain caused flooding in several low-lying streets.",
        "Tomorrow's forecast calls for clear skies and mild temperatures.",
        "The storm knocked out power to thousands of homes.",
        "Humidity levels are expected to spike by midweek.",
    ],
}


# ---------------------------------------------------------------------
# Single-cluster item-count sweep material -- 35 individually-
# distinguishable, topically-coherent sentences, for testing whether the
# synthetic k_c*~=23 capacity cliff (Section 4.4) appears in real
# embeddings. Nested prefixes of this list (first N) are used at each
# tested item count N, so this costs 35 real Ollama calls total
# (cached), not one fetch per item count tested.
# ---------------------------------------------------------------------
SINGLE_CLUSTER_TEXTS: List[str] = [
    "The cat curled up and fell asleep on the windowsill.",
    "My cat loves chasing the red laser dot around the room.",
    "She adopted a stray kitten from the shelter last week.",
    "The tabby cat knocked a glass off the kitchen counter.",
    "Our cat only eats wet food, never dry kibble.",
    "The old ginger cat sleeps most of the day on the porch.",
    "A black cat slipped in through the open garage door.",
    "The kitten got tangled in a ball of yarn again.",
    "Our neighbor's cat keeps wandering into our backyard.",
    "The vet said the cat needs to lose a little weight.",
    "The cat hissed at the vacuum cleaner and ran under the bed.",
    "Two cats were fighting over the same sunny spot on the rug.",
    "The cat scratched at the door until someone let her outside.",
    "A stray cat has been hanging around the apartment complex.",
    "The cat's whiskers twitched as it watched a bird outside.",
    "My cat refuses to drink water unless it's from the tap.",
    "The Siamese cat meowed loudly for its dinner at 6am.",
    "The cat's litter box needs to be cleaned twice a day.",
    "A fluffy white cat sat perfectly still on the bookshelf.",
    "The cat batted a pen off the desk onto the floor.",
    "Our cat greets us at the door every time we come home.",
    "The cat climbed the curtains to reach the top of the shelf.",
    "The shelter has a three-legged cat looking for adoption.",
    "The cat purred loudly while being brushed on the couch.",
    "A cat darted across the street just before the car passed.",
    "The kitten hid inside a cardboard box for most of the afternoon.",
    "The cat likes to sit on the laptop keyboard while I work.",
    "Our cat brought a dead mouse to the back door this morning.",
    "The cat stretched out fully in a patch of afternoon sun.",
    "The vet gave the cat a vaccine during its annual checkup.",
    "The cat knocked over a potted plant chasing a moth.",
    "A calico cat watched from the fence as the dog barked below.",
    "The cat groomed itself for nearly twenty minutes after eating.",
    "The kitten pounced on its sibling during a play session.",
    "The cat sat in the empty suitcase the moment it was opened.",
]


# ---------------------------------------------------------------------
# Genuinely unrelated real sentences -- 35 items, each drawn from a
# DIFFERENT topic/domain, deliberately avoiding any shared subject
# matter across items (unlike SINGLE_CLUSTER_TEXTS, which are all
# variations on one topic). This is the intended vehicle for testing
# whether the synthetic gamma_c->0 capacity cliff (k_c*~=23, Section
# 4.4) appears on real embeddings: SINGLE_CLUSTER_TEXTS' real measured
# cohesion sits around 0.6 (moderate, from shared topic content), which
# is NOT a fair test of the gamma_c->0 prediction. True unrelated real
# content should measure close to chance-level cohesion (w/n ~ 0.03),
# matching what independent synthetic patterns produce.
UNRELATED_CLUSTER_TEXTS: List[str] = [
    "The recipe called for a full cup of finely chopped basil leaves.",
    "The marathon route wound through five different neighborhoods downtown.",
    "Interest rates on the thirty-year mortgage ticked up half a point.",
    "The surgeon recommended physical therapy after the knee replacement.",
    "A cold front is expected to bring frost to the valley overnight.",
    "The novel's final chapter was rewritten three separate times.",
    "The satellite completed its orbit in just under ninety minutes.",
    "The blacksmith hammered the glowing iron into a curved blade.",
    "Ticket prices for the concert doubled within the first hour.",
    "The glacier has retreated nearly two kilometers since 1980.",
    "The committee voted to postpone the zoning decision until spring.",
    "The violinist tuned her instrument before the second movement.",
    "The startup's server costs tripled after the traffic spike.",
    "The archaeologists uncovered pottery shards dating back centuries.",
    "The airline canceled dozens of flights due to the storm.",
    "The beekeeper checked the hives for signs of disease.",
    "The senator's proposed bill faced opposition from both parties.",
    "The chess grandmaster resigned after losing his queen.",
    "The bakery sold out of sourdough loaves before noon.",
    "The submarine descended to a depth of three hundred meters.",
    "The toddler stacked the wooden blocks into a wobbly tower.",
    "The vineyard reported its best grape harvest in a decade.",
    "The mechanic replaced the timing belt and both spark plugs.",
    "The museum's new exhibit features Bronze Age artifacts.",
    "The hikers reached the summit just before sunset.",
    "The accountant flagged several discrepancies in the ledger.",
    "The orchestra rehearsed the symphony's final movement twice.",
    "The fisherman hauled in a net full of mackerel at dawn.",
    "The city council approved funding for a new bike lane.",
    "The astronomer spotted a faint comet near the horizon.",
    "The tailor adjusted the suit's sleeves by half an inch.",
    "The volcano showed increased seismic activity this week.",
    "The librarian reorganized the reference section by subject.",
    "The pilot requested an altitude change to avoid turbulence.",
    "The farmer rotated the crops to preserve the soil's nutrients.",
]


def synthesize_fake_embeddings(text_clusters: Dict[str, List[str]], embedding_dim: int,
                                rng: np.random.Generator, intra_noise: float = 0.6,
                                ) -> Dict[str, List[np.ndarray]]:
    """
    Offline stand-in for fetch_ollama_embedding: gives each named cluster
    its own random centroid in embedding space, then generates each
    member as centroid + noise. Purely for validating this script's
    pipeline end-to-end without a live Ollama server -- NOT a substitute
    for the real validation, which requires real embeddings.
    """
    result = {}
    for cluster_name, texts in text_clusters.items():
        centroid = rng.standard_normal(embedding_dim)
        members = [centroid + intra_noise * rng.standard_normal(embedding_dim) for _ in texts]
        result[cluster_name] = members
    return result


def fetch_real_embeddings(text_clusters: Dict[str, List[str]], model: str, host: str,
                           cache_path: str = None) -> Dict[str, List[np.ndarray]]:
    """
    Fetch real embeddings for every text in every cluster via Ollama.
    Simple on-disk cache (JSON) keyed by text, since embeddings for fixed
    text don't change and re-fetching is wasteful.
    """
    cache = {}
    if cache_path and Path(cache_path).exists():
        with open(cache_path) as f:
            raw = json.load(f)
        cache = {k: np.array(v) for k, v in raw.items()}

    result = {}
    updated = False
    for cluster_name, texts in text_clusters.items():
        embeddings = []
        for text in texts:
            if text in cache:
                embeddings.append(cache[text])
                continue
            print(f"  Fetching embedding for: {text[:60]}...")
            emb = fetch_ollama_embedding(text, model=model, host=host)
            cache[text] = emb
            embeddings.append(emb)
            updated = True
        result[cluster_name] = embeddings

    if cache_path and updated:
        with open(cache_path, "w") as f:
            json.dump({k: v.tolist() for k, v in cache.items()}, f)

    return result


def build_encoded_clusters(embeddings_by_cluster: Dict[str, List[np.ndarray]],
                            encoder: RandomProjectionEncoder) -> Dict[str, dict]:
    """
    For each cluster, encode every member embedding plus the cluster's
    centroid (the real-embedding stand-in for a synthetic reference
    pattern), and measure each member's empirical cohesion to that
    reference -- same shared_bit_fraction metric used throughout
    cluster_utils.py, so real and synthetic gamma_c values are directly
    comparable.
    """
    encoded = {}
    for cluster_name, embeddings in embeddings_by_cluster.items():
        centroid = np.mean(np.stack(embeddings), axis=0)
        reference_pattern = encoder.encode(centroid)
        member_patterns = [encoder.encode(e) for e in embeddings]
        cohesions = [shared_bit_fraction(reference_pattern, m, encoder.w) for m in member_patterns]
        encoded[cluster_name] = {
            "reference_pattern": reference_pattern,
            "member_patterns": member_patterns,
            "member_cohesions": cohesions,
            "mean_cohesion": float(np.mean(cohesions)),
        }
    return encoded


def run_validation(encoded_clusters: Dict[str, dict], vector_dim: int, num_locations: int,
                    r_values: Tuple[int, ...], n_trials: int, failure_threshold: float,
                    run_description: str, seed: int = 0) -> str:
    """
    Write every real-embedding-derived pattern into a fresh
    SparseDistributedMemory at each tested radius, read everything back,
    and score with capacity_experiment.compute_recall_metrics -- the
    exact same metric definitions used for the synthetic sweeps, so
    results land in the same CSV schema and can be compared directly
    against the synthetic capacity/interference results already in hand.
    """
    all_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for cluster_name, data in encoded_clusters.items():
        for member_pattern in data["member_patterns"]:
            all_pairs.append((member_pattern, data["reference_pattern"]))

    print(f"Real-embedding validation: {len(all_pairs)} items across {len(encoded_clusters)} clusters")
    for cluster_name, data in encoded_clusters.items():
        print(f"  {cluster_name}: mean_cohesion={data['mean_cohesion']:.4f} "
              f"(n={len(data['member_patterns'])} members)")

    csv_output_path = get_csv_output_path("real_embedding", run_description)
    start_time = time.perf_counter()

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "r", "n_items", "n_clusters", "n_trials",
            "mean_measured_cohesion", "mean_active_recall", "std_active_recall",
            "mean_active_precision", "mean_distinguishing_recall", "n_distinguishing_samples",
            "frac_recall_failure", "mean_confidence", "mean_match_ratio",
        ])

        mean_cohesion = float(np.mean([data["mean_cohesion"] for data in encoded_clusters.values()]))

        for r in r_values:
            all_results = []
            all_confidences = []
            for trial_idx in range(n_trials):
                trial_rng = np.random.default_rng([seed, r, trial_idx])
                sdm = SparseDistributedMemory(
                    vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                    enforce_min_activation=False, seed=int(child_rng(trial_rng).integers(2**32)),
                )
                for pattern, _ref in all_pairs:
                    sdm.write(pattern)
                for pattern, ref in all_pairs:
                    output, confidence = sdm.read(pattern)
                    all_results.append(compute_recall_metrics(pattern, output, reference=ref,
                                                                failure_threshold=failure_threshold))
                    all_confidences.append(float(confidence))

            s = _summarize(all_results, all_confidences)
            writer.writerow([
                vector_dim, num_locations, r, len(all_pairs), len(encoded_clusters), n_trials,
                round(mean_cohesion, 4), round(s["mean_recall"], 4), round(s["std_recall"], 4),
                round(s["mean_precision"], 4),
                round(s["mean_distinguishing"], 4) if s["mean_distinguishing"] is not None else "",
                s["n_distinguishing"], round(s["frac_failure"], 4), round(s["mean_conf"], 4),
                round(s["mean_match"], 4),
            ])
            dist_str = f"{s['mean_distinguishing']:.3f}" if s["mean_distinguishing"] is not None else "n/a"
            print(f"r={r:>3}  active_recall={s['mean_recall']:.3f}  distinguishing={dist_str}  "
                  f"frac_failure={s['frac_failure']:.3f}")

    write_manifest(csv_output_path, "real_embedding_validation", {
        "vector_dim": vector_dim, "num_locations": num_locations, "r_values": list(r_values),
        "n_trials": n_trials, "failure_threshold": failure_threshold, "seed": seed,
        "n_items": len(all_pairs), "n_clusters": len(encoded_clusters),
        "enforce_min_activation": False, "run_description": run_description,
    }, time.perf_counter() - start_time)
    print(f"\nResults -> {csv_output_path}")
    return csv_output_path


def frequency_vote_reference(member_patterns: List[np.ndarray], w: int) -> np.ndarray:
    """
    Alternative reference construction, for isolating whether real-cluster
    heterogeneity (see analyze_position_reliability) comes from the
    embeddings themselves or from encode(centroid)'s specific construction.

    encode(centroid) selects the w positions with the highest MEAN
    projected score across members -- a position can dominate the mean
    without being robustly present in most individual members' own top-w
    sets (a few members with a very high score can pull the mean up).

    This function instead counts how often each position appears in the
    35 members' own individual patterns and takes the w
    most-frequently-active positions -- a genuine "majority vote" of
    individual membership rather than a property of the averaged score.
    If real-cluster heterogeneity shrinks substantially under this
    construction, encode(centroid) was part of the cause. If it persists,
    the heterogeneity is a property of the real embeddings/projection
    itself, not this particular reference-construction choice.
    """
    counts = np.stack(member_patterns).sum(axis=0)  # (vector_dim,) activation count per position
    top_idx = np.argpartition(counts, -w)[-w:]
    reference = np.zeros(len(counts), dtype=int)
    reference[top_idx] = 1
    return reference


def run_diagnostic(encoded_clusters: Dict[str, dict], vector_dim: int, num_locations: int,
                    r_values: Tuple[int, ...], n_trials: int, failure_threshold: float,
                    seed: int = 0) -> None:
    """
    Prints PER-TRIAL mean recall at each radius, instead of the
    trial-averaged mean/std that run_validation reports. Averaging
    hides bimodality: a radius where trials split cleanly into
    "activated" (high recall) and "didn't activate" (near-zero recall)
    looks identical, in mean/std alone, to a radius that genuinely
    produces a noisy-but-unimodal intermediate recall every trial.
    Use this to distinguish the two before trusting a reported std as
    "just noise that more trials will average out."
    """
    all_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for data in encoded_clusters.values():
        for member_pattern in data["member_patterns"]:
            all_pairs.append((member_pattern, data["reference_pattern"]))

    for r in r_values:
        print(f"\nr={r}  ({n_trials} individual trials, one line each):")
        trial_recalls = []
        for trial_idx in range(n_trials):
            trial_rng = np.random.default_rng([seed, r, trial_idx])
            sdm = SparseDistributedMemory(
                vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                enforce_min_activation=False, seed=int(child_rng(trial_rng).integers(2**32)),
            )
            for pattern, _ref in all_pairs:
                sdm.write(pattern)
            item_recalls = []
            for pattern, ref in all_pairs:
                output, confidence = sdm.read(pattern)
                metrics = compute_recall_metrics(pattern, output, reference=ref,
                                                   failure_threshold=failure_threshold)
                item_recalls.append(metrics["active_bit_recall"])
            trial_mean = float(np.mean(item_recalls))
            trial_recalls.append(trial_mean)
            print(f"  trial {trial_idx:>2}: mean_recall={trial_mean:.4f}  "
                  f"(item range: {min(item_recalls):.3f}-{max(item_recalls):.3f})")

        trial_recalls = np.array(trial_recalls)
        print(f"  -> across-trial: mean={trial_recalls.mean():.4f} std={trial_recalls.std():.4f}")
        # cheap bimodality signal: split at the median and check if the
        # two halves are far apart relative to the overall spread
        sorted_r = np.sort(trial_recalls)
        low_half = sorted_r[:len(sorted_r) // 2]
        high_half = sorted_r[len(sorted_r) // 2:]
        if len(low_half) > 0 and len(high_half) > 0 and trial_recalls.std() > 0:
            gap = high_half.mean() - low_half.mean()
            gap_ratio = gap / trial_recalls.std()
            verdict = ("likely bimodal" if gap_ratio > 1.5 else
                       "ambiguous" if gap_ratio > 0.8 else "looks unimodal")
            print(f"  -> low-half mean={low_half.mean():.4f}  high-half mean={high_half.mean():.4f}  "
                  f"gap={gap:.4f}  gap/std={gap_ratio:.2f}  ({verdict} -- rough heuristic, "
                  f"eyeball the per-trial lines above too)")
        elif trial_recalls.std() == 0:
            print("  -> std=0: every trial landed identically, not bimodal")


def run_single_cluster_item_count_sweep(embeddings: List[np.ndarray], encoder: RandomProjectionEncoder,
                                         item_counts: Tuple[int, ...], r_values: Tuple[int, ...],
                                         vector_dim: int, num_locations: int, n_trials: int,
                                         failure_threshold: float, run_description: str,
                                         seed: int = 0) -> str:
    """
    Real-embedding analogue of capacity_experiment.py's --cliff sweep:
    does the synthetic k_c*~=23 capacity cliff (Section 4.4) appear when
    the patterns come from real embeddings instead of synthetic
    cohesion-controlled generation?

    Uses NESTED PREFIXES of `embeddings` (first N items) at each tested
    item count N, rather than fetching a fresh independent set per N --
    this costs one round of real Ollama calls total (len(embeddings)),
    not one round per item count.

    IMPORTANT ASYMMETRY vs. the synthetic cliff sweep: here, the
    reference (centroid) is recomputed from exactly the N items included
    at each step, so cohesion isn't held perfectly fixed across N the
    way synthetic gamma_c is -- a real cluster's measured cohesion can
    drift somewhat as more real, naturally-varying sentences join the
    centroid average. mean_measured_cohesion is reported per N
    specifically so this can be checked rather than assumed constant.

    Sweeps r_values too (default should include both the aggregate-
    optimal and individuation-optimal radii found in the r-sweep, since
    Chapter 7's field/particle bridge note predicts these might show
    different capacity behavior, not just a vertical offset).
    """
    csv_output_path = get_csv_output_path("real_embedding", run_description)
    total_configs = len(item_counts) * len(r_values)
    print(f"Real single-cluster item-count sweep: {total_configs} configs x {n_trials} trials each")
    start_time = time.perf_counter()

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "item_count", "r", "n_trials",
            "mean_measured_cohesion", "mean_active_recall", "std_active_recall", "min_active_recall",
            "mean_active_precision", "mean_distinguishing_recall", "n_distinguishing_samples",
            "frac_recall_failure", "mean_confidence", "mean_match_ratio",
        ])

        config_idx = 0
        for item_count in item_counts:
            if item_count > len(embeddings):
                print(f"  skipping item_count={item_count}: only {len(embeddings)} texts available")
                continue
            subset = embeddings[:item_count]
            centroid = np.mean(np.stack(subset), axis=0)
            reference_pattern = encoder.encode(centroid)
            member_patterns = [encoder.encode(e) for e in subset]
            cohesions = [shared_bit_fraction(reference_pattern, m, encoder.w) for m in member_patterns]
            mean_cohesion = float(np.mean(cohesions))
            pairs = [(m, reference_pattern) for m in member_patterns]

            for r in r_values:
                config_idx += 1
                all_results = []
                all_confidences = []
                for trial_idx in range(n_trials):
                    trial_rng = np.random.default_rng([seed, item_count, r, trial_idx])
                    sdm = SparseDistributedMemory(
                        vector_dim=vector_dim, num_locations=num_locations, access_radius=r,
                        enforce_min_activation=False, seed=int(child_rng(trial_rng).integers(2**32)),
                    )
                    for pattern, _ref in pairs:
                        sdm.write(pattern)
                    for pattern, ref in pairs:
                        output, confidence = sdm.read(pattern)
                        all_results.append(compute_recall_metrics(pattern, output, reference=ref,
                                                                    failure_threshold=failure_threshold))
                        all_confidences.append(float(confidence))

                s = _summarize(all_results, all_confidences)
                writer.writerow([
                    vector_dim, num_locations, item_count, r, n_trials,
                    round(mean_cohesion, 4), round(s["mean_recall"], 4), round(s["std_recall"], 4),
                    round(s["min_recall"], 4), round(s["mean_precision"], 4),
                    round(s["mean_distinguishing"], 4) if s["mean_distinguishing"] is not None else "",
                    s["n_distinguishing"], round(s["frac_failure"], 4), round(s["mean_conf"], 4),
                    round(s["mean_match"], 4),
                ])
                dist_str = f"{s['mean_distinguishing']:.3f}" if s["mean_distinguishing"] is not None else "n/a"
                print(f"[{config_idx}/{total_configs}] N={item_count:>3} r={r:>3} "
                      f"cohesion={mean_cohesion:.3f} -> active_recall={s['mean_recall']:.3f} "
                      f"distinguishing={dist_str} frac_failure={s['frac_failure']:.3f}")

    write_manifest(csv_output_path, "real_embedding_item_count_sweep", {
        "vector_dim": vector_dim, "num_locations": num_locations, "item_counts": list(item_counts),
        "r_values": list(r_values), "n_trials": n_trials, "failure_threshold": failure_threshold,
        "seed": seed, "enforce_min_activation": False, "run_description": run_description,
    }, time.perf_counter() - start_time)
    print(f"\nResults -> {csv_output_path}")
    return csv_output_path


def analyze_position_reliability(member_patterns: List[np.ndarray], reference_pattern: np.ndarray,
                                   label: str) -> np.ndarray:
    """
    For each of the reference pattern's w active positions, what fraction
    of members also have that position active? Returns the per-position
    sharing-frequency array (length w).

    Tests whether a cluster's cohesion is structurally HOMOGENEOUS (every
    reference bit shared by roughly the same fraction of members --
    cluster_utils.generate_clustered_patterns' synthetic construction
    guarantees this by resampling a uniform-random subset per member) or
    HETEROGENEOUS (some bits shared by nearly all members, others by
    almost none, at the same mean). A weighted-sum SDM read should
    reconstruct a homogeneous signal more reliably than a heterogeneous
    one at matched mean cohesion, since marginal low-reliability bits
    contribute noise rather than consistent reinforcement -- this is the
    leading hypothesis for why real clusters showed weaker recall than
    the synthetic model predicts at a matched nominal cohesion value.
    """
    ref_active_idx = np.flatnonzero(reference_pattern)
    members = np.stack(member_patterns)  # (n_members, vector_dim)
    freq = members[:, ref_active_idx].mean(axis=0)  # (w,) fraction of members sharing each ref bit

    print(f"\n{label}: per-position sharing frequency across the reference's {len(ref_active_idx)} bits")
    print(f"  mean={freq.mean():.3f}  std={freq.std():.3f}  min={freq.min():.3f}  max={freq.max():.3f}")
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.001]
    hist, _ = np.histogram(freq, bins=bins)
    for i in range(len(bins) - 1):
        print(f"  [{bins[i]:.1f}, {bins[i+1]:.1f}): {hist[i]:>3} positions")
    print(f"  (std as fraction of mean: {freq.std()/freq.mean():.3f} -- higher means more heterogeneous; "
          f"a matched-cohesion synthetic cluster should sit near the binomial-noise floor for this ratio)")

    return freq


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-embedding validation for CALM's SDM")
    parser.add_argument("--offline-check", action="store_true",
                         help="Use synthetic stand-in embeddings (no Ollama server needed) to "
                              "validate the pipeline runs correctly end-to-end. Run this first.")
    parser.add_argument("--diagnose-radius", action="store_true",
                         help="Print per-trial (not trial-averaged) recall at each --r-values "
                              "radius, to check whether high variance at a radius is bimodal "
                              "(trials splitting into activated/non-activated) or genuinely "
                              "noisy-unimodal. Combine with --offline-check to test on synthetic "
                              "data, or with --host to diagnose real cached embeddings.")
    parser.add_argument("--item-count-sweep", action="store_true",
                         help="Real-embedding analogue of capacity_experiment.py's --cliff sweep: "
                              "tests whether the synthetic k_c*~=23 capacity cliff appears with "
                              "real embeddings, using nested prefixes of SINGLE_CLUSTER_TEXTS.")
    parser.add_argument("--position-reliability", action="store_true",
                         help="Check whether the real cluster's cohesion is structurally "
                              "homogeneous (every reference bit shared by a similar fraction of "
                              "members, matching the synthetic model's construction) or "
                              "heterogeneous (a few nearly-always-shared core bits plus many "
                              "rarely-shared ones, at the same mean cohesion). Also builds a "
                              "matched-cohesion synthetic cluster for direct comparison.")
    parser.add_argument("--item-counts", type=int, nargs="+", default=[15, 18, 20, 22, 23, 24, 26, 30, 35])
    parser.add_argument("--unrelated", action="store_true",
                         help="Use UNRELATED_CLUSTER_TEXTS (35 sentences from 35 different topics, "
                              "no shared subject matter) instead of SINGLE_CLUSTER_TEXTS (all "
                              "cat-related paraphrases). Combine with --item-count-sweep to test "
                              "the actual gamma_c->0 capacity cliff prediction on real embeddings "
                              "-- SINGLE_CLUSTER_TEXTS' real cohesion sits around 0.6, which is "
                              "NOT a fair test of that prediction.")
    parser.add_argument("--host", default="http://localhost:11434",
                         help="Ollama server host, e.g. the Tailscale ThinkPad address")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--cache", default=None,
                         help="Path to a JSON cache file for fetched embeddings (avoids "
                              "re-fetching on repeat runs)")
    parser.add_argument("--vector-dim", type=int, default=1024)
    parser.add_argument("--num-locations", type=int, default=1000)
    parser.add_argument("--w", type=int, default=31)
    parser.add_argument("--r-values", type=int, nargs="+", default=[51, 53])
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0,
                         help="Seed for the offline-check embeddings and for the hard-location "
                              "addresses of every SDM trial (I-72). Same seed, same output.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    if args.item_count_sweep or args.position_reliability:
        text_pool = {"cliff_test": UNRELATED_CLUSTER_TEXTS if args.unrelated else SINGLE_CLUSTER_TEXTS}
    else:
        text_pool = DEFAULT_TEXT_CLUSTERS

    if args.offline_check:
        print("--offline-check: synthesizing stand-in embeddings, NOT calling Ollama.\n")
        embedding_dim = 768
        embeddings_by_cluster = synthesize_fake_embeddings(
            text_pool, embedding_dim=embedding_dim, rng=rng,
        )
        run_desc = "offline_check"
    else:
        print(f"Fetching real embeddings from {args.host} (model={args.model})...\n")
        embeddings_by_cluster = fetch_real_embeddings(
            text_pool, model=args.model, host=args.host, cache_path=args.cache,
        )
        embedding_dim = len(next(iter(embeddings_by_cluster.values()))[0])
        print(f"\nDetected embedding_dim={embedding_dim} from live server response.\n")
        run_desc = "live"

    # Mean-center using a mean computed from a BROAD, topically-diverse
    # reference pool, NOT from whatever narrow pool is under test.
    # Centering removes whatever is shared across the pool the mean is
    # computed over -- for a genuinely diverse pool that's pure
    # anisotropy, but for a single-topic pool (e.g. SINGLE_CLUSTER_TEXTS,
    # all cats) the pool's own mean IS essentially that topic's defining
    # centroid, so centering against ITSELF would strip out the real
    # topical signal along with the anisotropy (confirmed: doing this
    # collapsed the topical item-count-sweep's cohesion to ~0.06, which
    # is wrong -- that cluster has genuine shared content). Using a
    # fixed, broad reference mean (spanning all this file's text sets)
    # for every experiment avoids that failure mode while still removing
    # genuine anisotropy, including correctly for UNRELATED_CLUSTER_TEXTS
    # specifically, where there IS no single dominant topic to
    # accidentally erase, so this reference-pool mean still collapses
    # its cohesion to near chance level as intended.
    reference_pool_texts = sorted(set(
        [t for texts in DEFAULT_TEXT_CLUSTERS.values() for t in texts]
        + SINGLE_CLUSTER_TEXTS + UNRELATED_CLUSTER_TEXTS
    ))
    print(f"Building centering reference mean from {len(reference_pool_texts)} texts "
          f"spanning all text sets in this file (not just the pool under test)...")
    if args.offline_check:
        ref_rng = np.random.default_rng(args.seed + 1)  # different stream from the main synthesis
        ref_embeddings_dict = synthesize_fake_embeddings(
            {"reference_pool": reference_pool_texts}, embedding_dim=embedding_dim, rng=ref_rng,
        )
    else:
        ref_embeddings_dict = fetch_real_embeddings(
            {"reference_pool": reference_pool_texts}, model=args.model, host=args.host,
            cache_path=args.cache,
        )
    mean_embedding, _discard = mean_center(ref_embeddings_dict["reference_pool"])
    print(f"mean_embedding_norm={np.linalg.norm(mean_embedding):.2f} (computed from the broad "
          f"reference pool, applied to whichever narrower pool is actually under test)\n")

    embeddings_by_cluster = {
        cluster: [e - mean_embedding for e in embs]
        for cluster, embs in embeddings_by_cluster.items()
    }

    encoder = RandomProjectionEncoder(embedding_dim=embedding_dim, vector_dim=args.vector_dim,
                                       w=args.w, seed=1)

    if args.item_count_sweep:
        run_single_cluster_item_count_sweep(
            embeddings_by_cluster["cliff_test"],
            encoder=encoder,
            item_counts=tuple(args.item_counts),
            r_values=tuple(args.r_values),
            vector_dim=args.vector_dim,
            num_locations=args.num_locations,
            n_trials=args.n_trials,
            failure_threshold=0.9,
            run_description=f"{run_desc}_{'unrelated_' if args.unrelated else ''}item_count_sweep",
            seed=args.seed,
        )
    elif args.position_reliability:
        from core.sdm.cluster_utils import generate_clustered_patterns

        cluster_name = "cliff_test" if "cliff_test" in embeddings_by_cluster else next(iter(embeddings_by_cluster))
        real_embeddings = embeddings_by_cluster[cluster_name]
        centroid = np.mean(np.stack(real_embeddings), axis=0)
        real_reference = encoder.encode(centroid)
        real_members = [encoder.encode(e) for e in real_embeddings]
        real_cohesion = float(np.mean([shared_bit_fraction(real_reference, m, encoder.w)
                                        for m in real_members]))
        print(f"Real cluster '{cluster_name}': n={len(real_members)} members, "
              f"mean_measured_cohesion={real_cohesion:.4f}")

        analyze_position_reliability(real_members, real_reference, label="REAL cluster (centroid-mean reference)")

        alt_reference = frequency_vote_reference(real_members, encoder.w)
        alt_cohesion = float(np.mean([shared_bit_fraction(alt_reference, m, encoder.w) for m in real_members]))
        overlap_with_centroid_ref = shared_bit_fraction(real_reference, alt_reference, encoder.w)
        print(f"\nAlternative reference (majority-vote, same real members): "
              f"mean_cohesion={alt_cohesion:.4f}, "
              f"overlap with centroid-mean reference={overlap_with_centroid_ref:.4f}")
        analyze_position_reliability(real_members, alt_reference, label="REAL cluster (majority-vote reference)")

        # Matched-cohesion synthetic comparison, same n_members and w
        synth_rng = np.random.default_rng(args.seed)
        synth_reference, synth_members = generate_clustered_patterns(
            args.vector_dim, args.w, real_cohesion, len(real_members), rng=synth_rng,
        )
        synth_measured_cohesion = float(np.mean([shared_bit_fraction(synth_reference, m, args.w)
                                                   for m in synth_members]))
        print(f"\nMatched synthetic cluster: target_cohesion={real_cohesion:.4f}, "
              f"measured_cohesion={synth_measured_cohesion:.4f}")
        analyze_position_reliability(synth_members, synth_reference, label="SYNTHETIC cluster (matched cohesion)")
    else:
        encoded_clusters = build_encoded_clusters(embeddings_by_cluster, encoder)

        if args.diagnose_radius:
            run_diagnostic(
                encoded_clusters,
                vector_dim=args.vector_dim,
                num_locations=args.num_locations,
                r_values=tuple(args.r_values),
                n_trials=args.n_trials,
                failure_threshold=0.9,
                seed=args.seed,
            )
        else:
            run_validation(
                encoded_clusters,
                vector_dim=args.vector_dim,
                num_locations=args.num_locations,
                r_values=tuple(args.r_values),
                n_trials=args.n_trials,
                failure_threshold=0.9,
                run_description=run_desc,
                seed=args.seed,
            )