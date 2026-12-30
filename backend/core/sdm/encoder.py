# backend/core/sdm/encoder.py
"""
Real-embedding -> fixed-cardinality binary pattern encoder.

The real_embedding_validation experiment needs to convert real semantic
embeddings (e.g. from qwen2.5:7b via Ollama) into patterns compatible with
CALM's validated addressing scheme: exactly w active bits out of n
(fixed-weight hypergeometric, matching SparseDistributedMemory,
cluster_utils.py, and the Section 3.2 cohesion definition used throughout
the R3 paper). A plain sign-based binarization (one bit per embedding
dimension) can't do this -- it doesn't produce a fixed number of active
bits, and its dimensionality is tied to the embedding model rather than to
n=1024.

Mechanism: top-w random projection hashing (a fixed-cardinality variant of
SimHash). A fixed random Gaussian projection matrix R of shape
(embedding_dim, n) is generated once. Each embedding e is projected via
e @ R, giving n real-valued scores; the w positions with the highest score
become the pattern's active (1) bits, everything else 0. This guarantees
exactly w active bits per pattern while preserving relative similarity:
embeddings with high cosine similarity project to highly overlapping
top-w sets (shared active bits, i.e. cohesion), and embeddings with low
similarity project to close-to-chance overlap -- exactly the property
generate_clustered_patterns() in cluster_utils.py provides for synthetic
data, now available for real embeddings too.

The SAME projection matrix must be reused across every embedding encoded
within one experiment (save/load support below) -- a fresh random
projection per call would destroy the similarity-preserving property
that makes cohesion meaningful.

Validate before trusting: run this file directly to check that measured
shared-bit fraction between encoded pairs tracks true cosine similarity
across a controlled similarity sweep, and that unrelated embeddings land
at chance level (w/n).
"""

from typing import List, Optional, Tuple

import numpy as np


class RandomProjectionEncoder:
    """Encodes real-valued embeddings into fixed-cardinality (w-of-n) binary
    patterns via top-w random projection hashing. See module docstring."""

    def __init__(self, embedding_dim: int, vector_dim: int = 1024, w: int = 31,
                 seed: Optional[int] = None, projection: Optional[np.ndarray] = None):
        self.embedding_dim = embedding_dim
        self.vector_dim = vector_dim
        self.w = w
        if projection is not None:
            if projection.shape != (embedding_dim, vector_dim):
                raise ValueError(
                    f"projection shape {projection.shape} does not match "
                    f"(embedding_dim={embedding_dim}, vector_dim={vector_dim})"
                )
            self.projection = projection
        else:
            rng = np.random.default_rng(seed)
            self.projection = rng.standard_normal((embedding_dim, vector_dim))

    def encode(self, embedding: np.ndarray) -> np.ndarray:
        """Encode one real-valued embedding into a fixed-cardinality (w-of-n)
        binary pattern."""
        embedding = np.asarray(embedding, dtype=float)
        if embedding.shape != (self.embedding_dim,):
            raise ValueError(
                f"embedding shape {embedding.shape} != expected ({self.embedding_dim},)"
            )
        scores = embedding @ self.projection  # (vector_dim,)
        top_idx = np.argpartition(scores, -self.w)[-self.w:]
        pattern = np.zeros(self.vector_dim, dtype=int)
        pattern[top_idx] = 1
        return pattern

    def encode_batch(self, embeddings: np.ndarray) -> np.ndarray:
        """Encode a (num_items, embedding_dim) array into a
        (num_items, vector_dim) fixed-cardinality binary array."""
        return np.stack([self.encode(e) for e in embeddings])

    def save(self, path: str):
        """Persist the projection matrix so later runs reuse the exact same
        encoding -- required for cohesion to be meaningful across sessions."""
        np.save(path, self.projection)

    @classmethod
    def load(cls, path: str, vector_dim: int = 1024, w: int = 31) -> "RandomProjectionEncoder":
        projection = np.load(path)
        embedding_dim = projection.shape[0]
        return cls(embedding_dim=embedding_dim, vector_dim=vector_dim, w=w, projection=projection)


def shared_bit_fraction(a: np.ndarray, b: np.ndarray, w: int) -> float:
    """Measured cohesion between two encoded patterns -- same definition as
    cluster_utils.empirical_cohesion, duplicated here to keep this module
    self-contained for validation."""
    if w == 0:
        return 0.0
    return int(np.sum((a == 1) & (b == 1))) / w


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def mean_center(embeddings: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Subtracts the mean embedding from every embedding in the set.
    Standard correction for anisotropy in raw hidden-state embeddings
    (e.g. qwen2.5:7b's /api/embeddings, which returns a raw hidden
    state, not a dedicated embedding head): such embeddings tend to
    cluster around a shared dominant direction common to nearly all
    text, which inflates cosine similarity for unrelated pairs and
    biases top-w projection encoding toward "universal" bits that
    dominate regardless of true content (confirmed: two genuinely
    unrelated real sentence sets measured nearly the SAME shared-bit
    cohesion, ~0.55, before this was applied here). Must use the SAME
    mean for every embedding compared against each other -- centering
    a query with a different mean than the stored content it's compared
    against defeats the purpose.

    First applied in sdm_chat_demo.py; moved here so every script that
    encodes real embeddings shares one definition instead of drifting
    copies.
    """
    mean_embedding = np.mean(np.stack(embeddings), axis=0)
    centered = [e - mean_embedding for e in embeddings]
    return mean_embedding, centered


# ---------------------------------------------------------------------
# Ollama embedding fetcher -- thin wrapper, deliberately separate from the
# pure encoding math above so RandomProjectionEncoder can be validated and
# used offline/in tests without a live Ollama server. NOT validated in
# this sandbox (no network access to the Tailscale-connected ThinkPad
# server from here) -- test this specific function against the real
# server before relying on it. The encode() path is validated
# independently below using synthetic embeddings, so a working
# fetch_ollama_embedding() plus the validated encoder is sufficient to
# trust the full real_embedding_validation pipeline.
# ---------------------------------------------------------------------

def fetch_ollama_embedding(text: str, model: str = "qwen2.5:7b",
                            host: str = "http://localhost:11434") -> np.ndarray:
    """Fetch a real embedding for `text` from an Ollama server's
    /api/embeddings endpoint. Point `host` at the ThinkPad server's
    Tailscale address for the live setup."""
    import requests  # local import: keeps this optional dependency out of
                      # the way for anyone using only the pure-numpy encoder
    response = requests.post(
        f"{host}/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return np.array(data["embedding"], dtype=float)


if __name__ == "__main__":
    # Validation: does shared-bit fraction between encoded patterns track
    # true cosine similarity across a controlled similarity sweep, and do
    # unrelated embeddings land at chance level? Run this before trusting
    # encode() on real embeddings.
    rng = np.random.default_rng(0)
    embedding_dim = 768  # placeholder -- set to qwen2.5:7b's actual embedding
                         # dimension once fetch_ollama_embedding is confirmed
                         # against the real server; the encoder adapts to
                         # whatever embedding_dim it's constructed with.
    vector_dim, w = 1024, 31

    encoder = RandomProjectionEncoder(embedding_dim=embedding_dim, vector_dim=vector_dim, w=w, seed=1)

    base = rng.standard_normal(embedding_dim)
    base_pattern = encoder.encode(base)

    print("Controlled similarity sweep (synthetic embeddings):")
    print(f"{'noise_scale':>12} {'true_cosine':>12} {'shared_bit_frac':>16}")
    for noise_scale in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0]:
        noisy = base + noise_scale * rng.standard_normal(embedding_dim)
        noisy_pattern = encoder.encode(noisy)
        cos = cosine_similarity(base, noisy)
        shared = shared_bit_fraction(base_pattern, noisy_pattern, w)
        print(f"{noise_scale:>12.2f} {cos:>12.4f} {shared:>16.4f}")

    print("\nUnrelated-embedding baseline (expect shared_bit_frac near chance level):")
    unrelated_shared = []
    for _ in range(50):
        other = rng.standard_normal(embedding_dim)
        other_pattern = encoder.encode(other)
        unrelated_shared.append(shared_bit_fraction(base_pattern, other_pattern, w))
    print(f"  mean shared_bit_frac over 50 unrelated pairs: {np.mean(unrelated_shared):.4f}")
    print(f"  chance level for two independent w-of-{vector_dim} sets: {w / vector_dim:.4f}")

    print("\nSave/load round-trip check:")
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "projection.npy")
        encoder.save(path)
        reloaded = RandomProjectionEncoder.load(path, vector_dim=vector_dim, w=w)
        same = np.array_equal(encoder.encode(base), reloaded.encode(base))
        print(f"  reloaded encoder reproduces identical pattern: {same}")