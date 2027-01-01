"""E-15 step 1: embed the corpus once and cache it, so every test runs from the cache.

Live (on a machine that can reach the Ollama server):
    python -m core.experiments.e15_embed_corpus --host http://100.77.36.61:11434
writes core/experiments/e15_data/e15_embeddings.npz and e15_texts.json (commit both).

Offline pipeline check (no server; hashed bag-of-words stand-in, NOT real embeddings):
    python -m core.experiments.e15_embed_corpus --offline-check
writes to a temp folder and is never committed.
"""
import argparse
import json
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))

from core.experiments.e15_corpus import all_texts  # noqa: E402
from core.sdm.encoder import fetch_ollama_embedding  # noqa: E402

DATA = Path(__file__).resolve().parent / "e15_data"
DIM = 768


def fake_embedding(text):
    """Hashed bag of words: each word a fixed random vector, summed and normalised."""
    v = np.zeros(DIM)
    for w in text.lower().replace(",", " ").replace(".", " ").split():
        v += np.random.default_rng(zlib.crc32(w.encode())).standard_normal(DIM)
    return v / (np.linalg.norm(v) or 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="nomic-embed-text")
    ap.add_argument("--offline-check", action="store_true")
    args = ap.parse_args()

    texts = all_texts()
    out_dir = Path(tempfile.mkdtemp(prefix="e15_offline_")) if args.offline_check else DATA
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path, txt_path = out_dir / "e15_embeddings.npz", out_dir / "e15_texts.json"

    cache = {}
    if not args.offline_check and emb_path.exists() and txt_path.exists():
        old_t = json.load(open(txt_path))["texts"]
        old_e = np.load(emb_path)["embeddings"]
        cache = {t: e for t, e in zip(old_t, old_e)}
        print(f"  cache: {len(cache)} texts already embedded")

    vecs = []
    for i, t in enumerate(texts):
        if t in cache:
            vecs.append(cache[t])
            continue
        vecs.append(fake_embedding(t) if args.offline_check else fetch_ollama_embedding(t, model=args.model, host=args.host))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(texts)}", flush=True)
    emb = np.stack(vecs).astype(np.float32)
    np.savez_compressed(emb_path, embeddings=emb)
    json.dump({"texts": texts, "model": "offline-hashed-bow" if args.offline_check else args.model,
               "dim": int(emb.shape[1])}, open(txt_path, "w"))
    print(f"{len(texts)} texts, dim {emb.shape[1]} -> {emb_path}")
    if args.offline_check:
        print("OFFLINE STAND-IN: pipeline check only. Not real embeddings.")


if __name__ == "__main__":
    main()
