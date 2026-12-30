# backend/utils/sdm_chat_demo.py
"""
Interactive "talk to the SDM" demo -- question-answer clustering.

EARLIER DESIGN (superseded): each fact was stored as a single
declarative-statement pattern, and live questions were matched directly
against it. This failed systematically: cosine similarity between a
question and its matching declarative statement, after removing
embedding anisotropy via mean-centering, sat around 0.24-0.33 -- a real,
modest similarity, not a bug, but low enough that the lossy top-w
encoding (31 of 1024 bits) often landed on different dimensions for a
question than for its matching statement, even when cosine correctly
ranked them as the best pair among the twelve facts. Self-recall (a
pattern queried against itself) worked perfectly at r=53/56 -- the
write/read mechanics were never broken. The register mismatch between
"a question" and "a declarative statement" was the actual problem.

CURRENT DESIGN: apply the SAME cluster/cohesion methodology already
validated throughout the dissertation (cluster_utils.py,
capacity_experiment.py, real_embedding_validation.py) to this problem.
Each fact is stored as a small CLUSTER: its declarative statement plus
two question-phrasings of it, all embedded and written into the SDM
individually as members (exactly like generate_clustered_patterns'
members), with the cluster's REFERENCE being the centroid of all three.
A live question is then matched question-to-question-and-statement
(same-cluster members), not question-to-lone-statement -- reducing the
register mismatch by giving the live query multiple, differently-phrased
anchors to land near, rather than a single one.

This costs one round of real embedding calls (3 texts x 12 facts = 36)
to build the fact base, then works entirely from cache.

w=31/n=1024 is kept as the default, matching the addressing convention
every capacity/interference result in the dissertation depends on.
--w is exposed as an explicit opt-in for experimenting with a larger,
more robust encoding, but diverges from that validated convention --
a clear warning is printed whenever w != 31, so results from a --w run
are never mistaken for the research-validated addressing scheme.

Usage:
    python sdm_chat_demo.py --offline-check
        Validates the pipeline with synthetic stand-in embeddings.

    python sdm_chat_demo.py --host http://100.x.x.x:11434
        Real interactive loop.

    python sdm_chat_demo.py --r-sweep --cache sdm_chat_facts_cache.json
        Self-recall radius sweep using cached embeddings only.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from core.sdm.memory import SparseDistributedMemory  # noqa: E402
from core.sdm.encoder import RandomProjectionEncoder, fetch_ollama_embedding, cosine_similarity, mean_center  # noqa: E402


# ---------------------------------------------------------------------
# Fact database: each entry is a small cluster -- one declarative
# statement (also used as the displayed/generation-grounding answer)
# plus two question-phrasings of it. All three are embedded and written
# into the SDM as individual members of the same cluster.
# ---------------------------------------------------------------------
FACTS_DB: List[Dict] = [
    {
        "answer": "The Eiffel Tower was completed in 1889 for the World's Fair in Paris.",
        "questions": [
            "When was the Eiffel Tower completed?",
            "What year was the Eiffel Tower built?",
        ],
    },
    {
        "answer": "The Great Wall of China is not actually visible to the naked eye from space.",
        "questions": [
            "Can astronauts see the Great Wall of China from orbit?",
            "Is the Great Wall of China visible from space?",
        ],
    },
    {
        "answer": "The Sahara desert was a green, fertile region thousands of years ago.",
        "questions": [
            "Was the Sahara desert always a desert?",
            "Did the Sahara used to be green?",
        ],
    },
    {
        "answer": "The Amazon rainforest produces roughly 20% of the world's oxygen.",
        "questions": [
            "How much of the world's oxygen does the Amazon produce?",
            "What percentage of oxygen comes from the Amazon rainforest?",
        ],
    },
    {
        "answer": "Saturn's rings are made mostly of ice particles with some rocky debris.",
        "questions": [
            "What are Saturn's rings made of?",
            "What material makes up the rings of Saturn?",
        ],
    },
    {
        "answer": "Jupiter is the largest planet in the solar system by both mass and volume.",
        "questions": [
            "What's the biggest planet in the solar system?",
            "Which planet has the largest mass and volume?",
        ],
    },
    {
        "answer": "Neptune was the first planet located through mathematical prediction rather than direct observation.",
        "questions": [
            "Which planet was discovered through math instead of a telescope?",
            "How was Neptune first located?",
        ],
    },
    {
        "answer": "The Pacific Ocean is the largest and deepest of Earth's five oceans.",
        "questions": [
            "What's the biggest ocean on Earth?",
            "Which ocean is the deepest?",
        ],
    },
    {
        "answer": "Python's GIL prevents multiple native threads from executing Python bytecode at once.",
        "questions": [
            "What does Python's GIL do?",
            "Why can't Python threads run bytecode in parallel?",
        ],
    },
    {
        "answer": "Git was created by Linus Torvalds in 2005 to manage the Linux kernel source.",
        "questions": [
            "Who created Git?",
            "Why was Git originally created?",
        ],
    },
    {
        "answer": "REST APIs are typically stateless: each request carries all the information needed to process it.",
        "questions": [
            "What does it mean for a REST API to be stateless?",
            "Do REST API requests need to carry all their own context?",
        ],
    },
    {
        "answer": "Docker containers share the host OS kernel, unlike traditional virtual machines.",
        "questions": [
            "How do Docker containers differ from virtual machines?",
            "Do Docker containers have their own OS kernel?",
        ],
    },
]


def all_texts_flat(facts_db: List[Dict]) -> List[Tuple[str, int]]:
    """Every text (statement + question variants) across all facts,
    paired with which fact index it belongs to."""
    flat = []
    for fact_idx, fact in enumerate(facts_db):
        flat.append((fact["answer"], fact_idx))
        for q in fact["questions"]:
            flat.append((q, fact_idx))
    return flat


def load_or_fetch_embeddings(texts: List[str], model: str, host: str, cache_path: str) -> Dict[str, np.ndarray]:
    cache = {}
    if cache_path and Path(cache_path).exists():
        with open(cache_path) as f:
            raw = json.load(f)
        cache = {k: np.array(v) for k, v in raw.items()}

    updated = False
    for text in texts:
        if text in cache:
            continue
        print(f"  Fetching embedding for: {text[:60]}...")
        cache[text] = fetch_ollama_embedding(text, model=model, host=host)
        updated = True

    if cache_path and updated:
        with open(cache_path, "w") as f:
            json.dump({k: v.tolist() for k, v in cache.items()}, f)

    return cache


def ollama_generate(prompt: str, model: str, host: str) -> str:
    """NOT validated in this sandbox -- test against your real server
    before trusting output quality."""
    import requests
    response = requests.post(
        f"{host}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["response"]


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


# Rough, session-calibrated thresholds. IMPORTANT CAVEAT, discovered
# after the question-answer clustering redesign: with only 6 real trials
# observed at this stage, mean_hamming for CONFIRMED CORRECT matches
# spanned 29.2-38.0, while the two out-of-distribution questions (no
# correct answer in the fact base) landed at 30.8-31.0 -- squarely
# INSIDE that range, not above it. There is currently no threshold that
# cleanly separates "genuinely found the right fact" from "nothing
# relevant exists" using distance alone. Auto-skipping generation below
# a hard cutoff was therefore blocking correct answers without reliably
# catching incorrect ones -- worse than not gating at all. The gate now
# only fires at a very loose "something is clearly badly wrong" level;
# for everything else, generation proceeds and the prompt's own
# "say so if the fact doesn't answer it" instruction is the actual
# OOD safety net -- which already worked correctly and unprompted for
# the capital-of-Japan case in earlier sessions. Revisit this threshold
# once enough real trials accumulate to fit it properly (ideally with
# known true/false labels), rather than trusting a 6-point calibration.
MATCH_QUALITY_THRESHOLDS = {"strong": 15, "moderate": 30}
WEAK_GENERATION_SKIP_THRESHOLD = 55  # only auto-skip well outside anything observed so far


def classify_match_quality(hamming_dist: float) -> str:
    if hamming_dist <= MATCH_QUALITY_THRESHOLDS["strong"]:
        return "strong"
    if hamming_dist <= MATCH_QUALITY_THRESHOLDS["moderate"]:
        return "moderate"
    return "weak"


def build_sdm_ensemble(member_patterns: List[np.ndarray], n_ensemble: int, vector_dim: int,
                        num_locations: int, r: int) -> List[SparseDistributedMemory]:
    """N independently-addressed SDM instances (unseeded address
    generation in memory.py means each gets a genuinely different random
    hard-location draw), each with every cluster MEMBER pattern written
    in individually."""
    ensemble = []
    for _ in range(n_ensemble):
        sdm = SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations,
                                       access_radius=r, enforce_min_activation=False)
        for p in member_patterns:
            sdm.write(p)
        ensemble.append(sdm)
    return ensemble


def ensemble_retrieve_fact(query_pattern: np.ndarray, sdm_ensemble: List[SparseDistributedMemory],
                            reference_patterns: List[np.ndarray]) -> Tuple[int, float, int, np.ndarray]:
    """
    Queries every ensemble instance, then matches the reconstructed
    output against each FACT'S REFERENCE (cluster centroid pattern, not
    individual members) -- consistent with how real_embedding_validation
    matches against a cluster reference. Returns
    (winner_fact_idx, mean_hamming_to_winner, agreement_count, all_mean_hammings).
    """
    n_ensemble = len(sdm_ensemble)
    n_facts = len(reference_patterns)
    hamming_matrix = np.zeros((n_ensemble, n_facts), dtype=int)
    individual_picks = []

    for i, sdm in enumerate(sdm_ensemble):
        output_pattern, _confidence = sdm.read(query_pattern)
        for f in range(n_facts):
            hamming_matrix[i, f] = hamming_distance(output_pattern, reference_patterns[f])
        individual_picks.append(int(np.argmin(hamming_matrix[i])))

    mean_per_fact = hamming_matrix.mean(axis=0)
    winner_idx = int(np.argmin(mean_per_fact))
    agreement = sum(1 for pick in individual_picks if pick == winner_idx)
    return winner_idx, float(mean_per_fact[winner_idx]), agreement, mean_per_fact


def build_fact_base(host: str, model: str, cache_path: str, encoder_w: int, vector_dim: int,
                     center: bool):
    """
    Fetches/loads embeddings for every statement+question text, builds
    one cluster per fact (reference = centroid of that fact's 3 texts,
    members = each text's own encoding), and returns everything needed
    to write and query the SDM.
    """
    flat = all_texts_flat(FACTS_DB)
    texts = [t for t, _ in flat]
    print(f"Loading/fetching embeddings for {len(texts)} texts "
          f"({len(FACTS_DB)} facts x 3: statement + 2 question phrasings) from {host} (model={model})...")
    cache = load_or_fetch_embeddings(texts, model=model, host=host, cache_path=cache_path)
    embedding_dim = len(next(iter(cache.values())))
    print(f"embedding_dim={embedding_dim}\n")

    mean_embedding = None
    if center:
        all_embeddings = [cache[t] for t in texts]
        mean_embedding, centered = mean_center(all_embeddings)
        cache = {t: c for t, c in zip(texts, centered)}
        print(f"Mean-centering enabled. mean_embedding_norm={np.linalg.norm(mean_embedding):.2f}\n")

    if encoder_w != 31:
        print(f"** WARNING: w={encoder_w} diverges from the w=31/n=1024 addressing convention "
              f"validated throughout the dissertation's capacity/interference results. This is "
              f"an explicit opt-in experiment, not a research-validated configuration. **\n")

    encoder = RandomProjectionEncoder(embedding_dim=embedding_dim, vector_dim=vector_dim,
                                       w=encoder_w, seed=1)

    member_patterns = []
    member_fact_idx = []
    reference_patterns = []
    for fact_idx, fact in enumerate(FACTS_DB):
        fact_texts = [fact["answer"]] + fact["questions"]
        fact_embeddings = [cache[t] for t in fact_texts]
        centroid = np.mean(np.stack(fact_embeddings), axis=0)
        reference_patterns.append(encoder.encode(centroid))
        for t in fact_texts:
            member_patterns.append(encoder.encode(cache[t]))
            member_fact_idx.append(fact_idx)

    return encoder, mean_embedding, member_patterns, member_fact_idx, reference_patterns


def run_r_sweep(r_values: Tuple[int, ...], host: str, model: str, cache_path: str,
                 center: bool = True, encoder_w: int = 31, vector_dim: int = 1024,
                 num_locations: int = 1000, n_ensemble: int = 3) -> None:
    """
    Self-recall sweep at the CLUSTER level: write every member, then
    query with each fact's own REFERENCE pattern (not a member) -- tests
    whether the reference (which no single write ever inserted verbatim)
    reconstructs cleanly, a more realistic test than single-member
    self-recall since a live question is also never an exact stored
    pattern.
    """
    encoder, _mean, member_patterns, _member_fact_idx, reference_patterns = build_fact_base(
        host, model, cache_path, encoder_w, vector_dim, center,
    )

    print(f"Self-recall (reference-level) sweep across r={list(r_values)} "
          f"({n_ensemble}-instance ensemble each):\n")
    for r in r_values:
        ensemble = build_sdm_ensemble(member_patterns, n_ensemble=n_ensemble, vector_dim=vector_dim,
                                       num_locations=num_locations, r=r)
        correct = 0
        mean_hammings = []
        for i, ref_pattern in enumerate(reference_patterns):
            winner_idx, mean_hamming, agreement, _all = ensemble_retrieve_fact(
                ref_pattern, ensemble, reference_patterns,
            )
            mean_hammings.append(mean_hamming)
            if winner_idx == i:
                correct += 1
        print(f"  r={r:>4}  reference_self_recall={correct:>2}/{len(FACTS_DB)}  "
              f"mean_hamming_avg={np.mean(mean_hammings):.1f}")


# Standard test set used throughout prior sessions -- covers exact
# phrasing, paraphrase, same-topic confusion, and an out-of-distribution
# question with no correct answer in the fact base.
TEST_QUESTIONS: List[str] = [
    "When was the Eiffel Tower completed?",
    "Can astronauts actually see the Great Wall of China from orbit?",
    "What is Saturn's rings made of?",
    "What's the biggest planet?",
    "What's the capital of Japan?",
    "Who created Docker?",
]


def handle_question(question: str, encoder: RandomProjectionEncoder, mean_embedding, center: bool,
                     sdm_ensemble: List[SparseDistributedMemory], reference_patterns: List[np.ndarray],
                     model: str, host: str, n_ensemble: int, verbose: bool) -> None:
    """One question through the full retrieval + generation path -- shared
    by the interactive loop and --test batch mode so behavior is
    identical either way."""
    question_embedding = fetch_ollama_embedding(question, model=model, host=host)
    if center:
        question_embedding = question_embedding - mean_embedding
    question_pattern = encoder.encode(question_embedding)

    fact_idx, mean_hamming, agreement, all_mean_hammings = ensemble_retrieve_fact(
        question_pattern, sdm_ensemble, reference_patterns,
    )
    quality = classify_match_quality(mean_hamming)

    if verbose:
        ranked = np.argsort(all_mean_hammings)
        print(f"\n  [full ranking, closest first]")
        for rank, idx in enumerate(ranked[:4]):
            marker = " <-- winner" if idx == fact_idx else ""
            print(f"    {rank+1}. mean_hamming={all_mean_hammings[idx]:.1f}  "
                  f"{FACTS_DB[idx]['answer'][:65]}{marker}")

    print(f"\n  [SDM retrieval, {n_ensemble}-instance ensemble]  {FACTS_DB[fact_idx]['answer']}")
    print(f"                     (mean_hamming_dist={mean_hamming:.1f}, "
          f"agreement={agreement}/{n_ensemble} instances, match_quality={quality.upper()})")
    if agreement < n_ensemble:
        print(f"  ** Only {agreement}/{n_ensemble} instances agreed **")
    if quality == "weak":
        print(f"  ** Distance-based quality flag is WEAK -- but this signal doesn't currently "
              f"separate correct matches from no-match reliably at this sample size (see "
              f"MATCH_QUALITY_THRESHOLDS docstring); generation proceeds, use judgment **")
    if mean_hamming > WEAK_GENERATION_SKIP_THRESHOLD:
        print(f"\n  [Skipping generation -- distance is far outside anything observed as a real "
              f"match so far, this one is genuinely not worth grounding on]\n")
        return

    prompt = (
        f"Answer the question using ONLY the following fact as context. "
        f"If the fact doesn't actually answer the question, say so plainly.\n\n"
        f"Fact: {FACTS_DB[fact_idx]['answer']}\n\nQuestion: {question}\n\nAnswer:"
    )
    try:
        answer = ollama_generate(prompt, model=model, host=host)
        print(f"\n  [qwen2.5:7b answer, grounded in the SDM-retrieved fact above]\n  {answer.strip()}\n")
    except Exception as e:
        print(f"\n  (generation call failed: {e})\n")


def interactive_loop(host: str, model: str, cache_path: str, r: int, n_ensemble: int = 5,
                      encoder_w: int = 31, vector_dim: int = 1024, num_locations: int = 1000,
                      center: bool = True, verbose: bool = True, run_test_batch: bool = False) -> None:
    encoder, mean_embedding, member_patterns, member_fact_idx, reference_patterns = build_fact_base(
        host, model, cache_path, encoder_w, vector_dim, center,
    )

    print(f"Building an ensemble of {n_ensemble} independently-addressed SDM instances, "
          f"each with all {len(member_patterns)} member patterns (statement + question "
          f"phrasings for each of {len(FACTS_DB)} facts) written in...")
    sdm_ensemble = build_sdm_ensemble(member_patterns, n_ensemble=n_ensemble, vector_dim=vector_dim,
                                       num_locations=num_locations, r=r)

    print(f"Ready (r={r}). Ask a question, or 'quit' to exit.\n")

    if run_test_batch:
        print(f"--test: running {len(TEST_QUESTIONS)} standard test questions first...\n")
        for question in TEST_QUESTIONS:
            print(f"You: {question}")
            handle_question(question, encoder, mean_embedding, center, sdm_ensemble,
                             reference_patterns, model, host, n_ensemble, verbose)
        print("--test batch complete. Continuing with free input.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"quit", "exit"}:
            break

        handle_question(question, encoder, mean_embedding, center, sdm_ensemble,
                         reference_patterns, model, host, n_ensemble, verbose)


def run_offline_check(n_trials_questions: int = 6) -> None:
    """Validates the cluster-build + ensemble-retrieval pipeline with
    synthetic stand-in embeddings, no live server needed."""
    print("--offline-check: synthesizing stand-in embeddings, NOT calling Ollama.\n")
    rng = np.random.default_rng(0)
    embedding_dim = 768
    vector_dim, num_locations, w, r = 1024, 1000, 31, 53

    flat = all_texts_flat(FACTS_DB)
    fact_centroids = [rng.standard_normal(embedding_dim) for _ in FACTS_DB]
    fake_cache = {}
    for text, fact_idx in flat:
        fake_cache[text] = fact_centroids[fact_idx] + 0.3 * rng.standard_normal(embedding_dim)

    encoder = RandomProjectionEncoder(embedding_dim=embedding_dim, vector_dim=vector_dim, w=w, seed=1)
    member_patterns, member_fact_idx, reference_patterns = [], [], []
    for fact_idx, fact in enumerate(FACTS_DB):
        fact_texts = [fact["answer"]] + fact["questions"]
        fact_embeddings = [fake_cache[t] for t in fact_texts]
        centroid = np.mean(np.stack(fact_embeddings), axis=0)
        reference_patterns.append(encoder.encode(centroid))
        for t in fact_texts:
            member_patterns.append(encoder.encode(fake_cache[t]))
            member_fact_idx.append(fact_idx)

    ensemble = build_sdm_ensemble(member_patterns, n_ensemble=5, vector_dim=vector_dim,
                                   num_locations=num_locations, r=r)

    correct = 0
    for i in range(n_trials_questions):
        target_fact = i % len(FACTS_DB)
        question_embedding = fact_centroids[target_fact] + 0.1 * rng.standard_normal(embedding_dim)
        question_pattern = encoder.encode(question_embedding)

        fact_idx, mean_hamming, agreement, _all = ensemble_retrieve_fact(
            question_pattern, ensemble, reference_patterns,
        )
        hit = "OK" if fact_idx == target_fact else "MISS"
        quality = classify_match_quality(mean_hamming)
        print(f"Trial {i}: true_fact={target_fact}  retrieved_fact={fact_idx} "
              f"(mean_hamming={mean_hamming:.1f}, agreement={agreement}/5, {hit}, quality={quality})")
        if fact_idx == target_fact:
            correct += 1

    print(f"\nMatched the true fact in {correct}/{n_trials_questions} synthetic trials.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive SDM chat demo -- question-answer clustering")
    parser.add_argument("--offline-check", action="store_true")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--cache", default="sdm_chat_facts_cache.json")
    parser.add_argument("--r", type=int, default=53)
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--no-center", action="store_true")
    parser.add_argument("--w", type=int, default=31,
                         help="Active bits per pattern. Default 31 matches the "
                              "dissertation-validated w=31/n=1024 convention -- changing this "
                              "is an explicit opt-in experiment, not a validated configuration.")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--r-sweep", action="store_true")
    parser.add_argument("--r-sweep-values", type=int, nargs="+",
                         default=[40, 45, 50, 53, 56, 60, 65, 70, 75, 80, 90, 100])
    parser.add_argument("--test", action="store_true",
                         help="Run the 6 standard test questions automatically first, then "
                              "continue into free-form interactive input.")
    args = parser.parse_args()

    if args.offline_check:
        run_offline_check()
    elif args.r_sweep:
        run_r_sweep(tuple(args.r_sweep_values), host=args.host, model=args.model,
                    cache_path=args.cache, center=not args.no_center, encoder_w=args.w)
    else:
        interactive_loop(host=args.host, model=args.model, cache_path=args.cache, r=args.r,
                          n_ensemble=args.n_ensemble, encoder_w=args.w,
                          center=not args.no_center, verbose=not args.quiet,
                          run_test_batch=args.test)