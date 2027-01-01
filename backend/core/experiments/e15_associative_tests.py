"""E-15: associative-recall tests of the engine against nearest-neighbour baselines.

Items are real sentence embeddings (cached by e15_embed_corpus), encoded to weight-31 patterns
in 1024 bits by one random projection per seed, written into SparseDistributedMemory
(address weight 31, enforce_min_activation False, default read as in the app). A retrieval is
correct when the stored item that overlaps most with the memory's output is the target (a tie
counts as wrong; an empty read is wrong).

Methods compared on the same stored items and cues:
  sdm       read(cue code), then the stored code with the largest overlap with the output
  knn_code  stored code with the largest overlap with the cue code (same information as the SDM)
  knn_emb   stored item with the largest cosine similarity between raw embeddings

Tests: (1) cue degradation (keep 100 / 70 / 50 / 30 percent of the words, and a paraphrase),
(4) load curve, (2) one-shot insertion, (3) update and forget. Predictions were recorded in
the tracker (Experiments, E-15) before any run.

Run from backend/:  python -m core.experiments.e15_associative_tests
Pipeline check:     python -m core.experiments.e15_associative_tests --data DIR --seeds 2
"""
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.sdm.memory import SparseDistributedMemory, sparse_weight  # noqa: E402
from core.sdm.encoder import RandomProjectionEncoder, shared_bit_fraction  # noqa: E402
from core.experiments.e03_crosstalk import act  # noqa: E402
from core.experiments.e14_gamma_load_sweep import predict as e14_predict  # noqa: E402
from core.experiments.e15_corpus import (  # noqa: E402
    THEMES, PARAPHRASES, NEW_FACTS, UPDATES, KEEP_FRACTIONS, N_DRAWS, dropout_cue,
)
from SDMPreMark import get_csv_output_path, write_manifest  # noqa: E402

N_DIM, L = 1024, 1000
R_VALUES = (54, 56)
DATA = Path(__file__).resolve().parent / "e15_data"
LOAD_N = (8, 16, 24, 32, 40, 48, 56, 64)


class Ctx:
    def __init__(self, data_dir, seed):
        meta = json.load(open(Path(data_dir) / "e15_texts.json"))
        self.texts = meta["texts"]
        self.model = meta["model"]
        self.emb = np.load(Path(data_dir) / "e15_embeddings.npz")["embeddings"].astype(float)
        self.row = {t: i for i, t in enumerate(self.texts)}
        self.w = sparse_weight(N_DIM, 0.03)
        self.enc = RandomProjectionEncoder(self.emb.shape[1], N_DIM, self.w, seed=1000 + seed)
        self._code = {}

    def e(self, text):
        return self.emb[self.row[text]]

    def code(self, text):
        if text not in self._code:
            self._code[text] = self.enc.encode(self.e(text))
        return self._code[text]


def pick(scores, target):
    """True if `target` is the unique maximum of `scores`."""
    top = scores.max()
    return bool(scores[target] == top and np.sum(scores == top) == 1)


def items_for(n_per_theme):
    return [(t, j, THEMES[t][1][j]) for t in range(len(THEMES)) for j in range(n_per_theme)]


def build(ctx, r, rng, items):
    sdm = SparseDistributedMemory(vector_dim=N_DIM, num_locations=L, access_radius=r,
                                  enforce_min_activation=False, seed=int(rng.integers(2**32)))
    for _, _, text in items:
        sdm.write(ctx.code(text))
    return sdm


def retrieve(ctx, sdm, cue_text, stored_texts):
    """(scores_sdm, scores_knn_code, scores_knn_emb) over the stored texts for one cue."""
    codes = np.stack([ctx.code(t) for t in stored_texts])
    embs = np.stack([ctx.e(t) for t in stored_texts])
    cue_code, cue_emb = ctx.code(cue_text), ctx.e(cue_text)
    out, _ = sdm.read(cue_code)
    cos = embs @ cue_emb / (np.linalg.norm(embs, axis=1) * np.linalg.norm(cue_emb) + 1e-12)
    return codes @ out, codes @ cue_code, cos


def hits(ctx, sdm, cue_text, stored_texts, target_text):
    t = stored_texts.index(target_text)
    s, k, c = retrieve(ctx, sdm, cue_text, stored_texts)
    # Prediction from the exact overlap law (E-01): the read can only return the target if the
    # cue activates at least one location that the stored code activated; with E = L p_both
    # such locations in expectation, P(at least one) = 1 - exp(-E).
    n11 = int(ctx.code(cue_text) @ ctx.code(target_text))
    e_shared = L * act(ctx.w, n11, sdm.access_radius)[1]
    return {"sdm": pick(s, t), "knn_code": pick(k, t), "knn_emb": pick(c, t),
            "sdm_pred": float(1.0 - np.exp(-e_shared))}


def mean_hits(rows):
    return {m: float(np.mean([h[m] for h in rows])) for m in ("sdm", "sdm_pred", "knn_code", "knn_emb")} if rows else {}


def cohesion(ctx, n_per_theme=8):
    """Mean shared-bit fraction of each item with its theme's centroid code."""
    vals = []
    for t, (_, sents) in enumerate(THEMES):
        ref = ctx.enc.encode(np.mean([ctx.e(s) for s in sents[:n_per_theme]], axis=0))
        vals += [shared_bit_fraction(ref, ctx.code(s), ctx.w) for s in sents[:n_per_theme]]
    return float(np.mean(vals))


def run_seed(ctx, seed, r, out):
    rng = np.random.default_rng([15, seed, r])

    # Test 1: cue degradation, 4 items per theme = 32 stored
    items = items_for(4)
    stored = [t for _, _, t in items]
    sdm = build(ctx, r, rng, items)
    acc = {}
    for th, j, text in items:
        cues = {"full": [text]}
        for keep in KEEP_FRACTIONS:
            cues[f"keep{int(round(keep * 100))}"] = [dropout_cue(text, keep, d) for d in range(N_DRAWS)]
        if (th, j) in PARAPHRASES:
            cues["paraphrase"] = [PARAPHRASES[(th, j)]]
        for name, cl in cues.items():
            for c in cl:
                acc.setdefault(name, []).append(hits(ctx, sdm, c, stored, text))
    for name, rows in acc.items():
        for m, v in mean_hits(rows).items():
            out.append(("cue_degradation", seed, r, 32, name, m, v))

    # Test 4: load curve, cues full and keep50
    for n in LOAD_N:
        items = items_for(n // 8)
        stored = [t for _, _, t in items]
        sdm = build(ctx, r, rng, items)
        acc = {"full": [], "keep50": []}
        for _, _, text in items:
            acc["full"].append(hits(ctx, sdm, text, stored, text))
            for d in range(N_DRAWS):
                acc["keep50"].append(hits(ctx, sdm, dropout_cue(text, 0.5, d), stored, text))
        for name, rows in acc.items():
            for m, v in mean_hits(rows).items():
                out.append(("load", seed, r, n, name, m, v))

    # Test 2: one-shot insertion. Base set size: 32 at r = 54, 16 at r = 56 (near its edge).
    per_theme = 4 if r == 54 else 2
    base = items_for(per_theme)
    stored = [t for _, _, t in base]
    sdm = build(ctx, r, rng, base)
    n0 = len(base)

    def old_rate(sd, st, cue="full"):
        rows = []
        for _, _, text in base:
            cl = [text] if cue == "full" else [dropout_cue(text, 0.5, d) for d in range(N_DRAWS)]
            rows += [hits(ctx, sd, c, st, text) for c in cl]
        return mean_hits(rows)

    before = {c: old_rate(sdm, stored, c) for c in ("full", "keep50")}
    new_hits = []
    for nf in NEW_FACTS:
        sdm.write(ctx.code(nf))
        stored.append(nf)
        new_hits.append(hits(ctx, sdm, nf, stored, nf))
    after = {c: old_rate(sdm, stored, c) for c in ("full", "keep50")}
    for m, v in mean_hits(new_hits).items():
        out.append(("insert", seed, r, n0, "new_fact_full", m, v))
    for c in ("full", "keep50"):
        for m in ("sdm", "knn_code", "knn_emb"):
            out.append(("insert", seed, r, n0, f"old_{c}_before", m, before[c][m]))
            out.append(("insert", seed, r, n0, f"old_{c}_after", m, after[c][m]))

    # Test 3: delete and update on the same base set (fresh memory)
    sdm = build(ctx, r, rng, base)
    stored = [t for _, _, t in base]
    codes_all = {t: ctx.code(t) for t in stored}
    upd = [(k, v) for k, v in UPDATES.items() if k[1] < per_theme or True]
    base_texts = set(stored)

    # delete: one item per theme (its first stored item)
    delete_targets = [THEMES[t][1][0] for t in range(len(THEMES))]
    rec_before, rec_after, uni_before, uni_after = [], [], [], []
    mates_before, mates_after = [], []
    for victim in delete_targets:
        sd = copy.deepcopy(sdm)
        th = next(i for i, (_, ss) in enumerate(THEMES) if victim in ss)
        others = [t for t in stored if t != victim]
        pat = ctx.code(victim)
        others_union = np.max(np.stack([ctx.code(t) for t in others]), axis=0)
        unique = (pat == 1) & (others_union == 0)
        mates = [t for t in others if t in THEMES[th][1]]

        def recalls(sdx):
            o, _ = sdx.read(pat)
            act = pat == 1
            return (float(np.sum(act & (o == 1)) / act.sum()),
                    float(np.sum(unique & (o == 1)) / unique.sum()) if unique.any() else np.nan)

        ra, ua = recalls(sd)
        mb = mean_hits([hits(ctx, sd, m, stored, m) for m in mates])
        snapshot = sd.memory.copy()
        sd.write(pat, strength=-1)
        # exact inverse check: writing it again restores the counters
        chk = copy.deepcopy(sd)
        chk.write(pat, strength=1)
        assert np.array_equal(chk.memory, snapshot), "delete is not the exact inverse of write"
        rb, ub = recalls(sd)
        ma = mean_hits([hits(ctx, sd, m, others, m) for m in mates])
        rec_before.append(ra); rec_after.append(rb); uni_before.append(ua); uni_after.append(ub)
        mates_before.append(mb["sdm"]); mates_after.append(ma["sdm"])
    for name, vals in (("recall_before", rec_before), ("recall_after", rec_after),
                       ("unique_recall_before", uni_before), ("unique_recall_after", uni_after),
                       ("mates_hit_before", mates_before), ("mates_hit_after", mates_after)):
        out.append(("delete", seed, r, len(stored), name, "sdm", float(np.nanmean(vals))))

    # update: old text -> new text for the 8 updates whose old item is stored in the base set
    res = {"write_only_old_to_old": [], "write_only_new_to_new": [],
           "delete_write_old_to_new": [], "delete_write_new_to_new": []}
    overlaps = []
    for (th, j), new_text in UPDATES.items():
        old_text = THEMES[th][1][j]
        if old_text not in base_texts:
            continue
        overlaps.append(shared_bit_fraction(ctx.code(old_text), ctx.code(new_text), ctx.w))
        # (i) write new only: both stay
        s1 = copy.deepcopy(sdm)
        s1.write(ctx.code(new_text))
        st1 = stored + [new_text]
        res["write_only_old_to_old"].append(hits(ctx, s1, old_text, st1, old_text)["sdm"])
        res["write_only_new_to_new"].append(hits(ctx, s1, new_text, st1, new_text)["sdm"])
        # (ii) delete old, write new
        s2 = copy.deepcopy(sdm)
        s2.write(ctx.code(old_text), strength=-1)
        s2.write(ctx.code(new_text))
        st2 = [t for t in stored if t != old_text] + [new_text]
        res["delete_write_old_to_new"].append(hits(ctx, s2, old_text, st2, new_text)["sdm"])
        res["delete_write_new_to_new"].append(hits(ctx, s2, new_text, st2, new_text)["sdm"])
    for name, vals in res.items():
        if vals:
            out.append(("update", seed, r, len(stored), name, "sdm", float(np.mean(vals))))
    if overlaps:
        out.append(("update", seed, r, len(stored), "old_new_code_overlap", "-", float(np.mean(overlaps))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    out = []
    start = time.perf_counter()
    model = None
    cohs = []
    for seed in range(args.seeds):
        ctx = Ctx(args.data, seed)
        model = ctx.model
        cohs.append(cohesion(ctx))
        for r in R_VALUES:
            run_seed(ctx, seed, r, out)
        print(f"  seed {seed + 1}/{args.seeds} done ({time.perf_counter() - start:.0f}s)", flush=True)
    seconds = time.perf_counter() - start
    gamma_hat = float(np.mean(cohs))

    csv_path = get_csv_output_path("associative", "e15")
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["test", "seed", "r", "N", "name", "method", "value"])
        for row in out:
            wr.writerow([row[0], row[1], row[2], row[3], row[4], row[5], round(row[6], 4)])

    def agg(test, r, N, name, method):
        v = [row[6] for row in out if row[0] == test and row[2] == r and (N is None or row[3] == N)
             and row[4] == name and row[5] == method and not np.isnan(row[6])]
        return (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else (float("nan"), float("nan"))

    print(f"\nEmbedding model: {model}; measured cohesion of items to their theme centroid code: {gamma_hat:.3f}")
    for r in R_VALUES:
        print(f"\n=== r = {r} ===")
        print("Test 1, cue degradation (32 stored): top-1 hit rate, mean +- sd over seeds")
        for name in ("full", "keep70", "keep50", "keep30", "paraphrase"):
            cells = []
            for m in ("sdm", "sdm_pred", "knn_code", "knn_emb"):
                mu, sd = agg("cue_degradation", r, 32, name, m)
                cells.append(f"{m} {mu:.3f}+-{sd:.3f}")
            print(f"  {name:10s} " + "   ".join(cells))
        print("Test 4, load curve: cue full | keep50")
        for n in LOAD_N:
            line = []
            for name in ("full", "keep50"):
                line.append(" ".join(f"{m} {agg('load', r, n, name, m)[0]:.2f}" for m in ("sdm", "sdm_pred", "knn_code", "knn_emb")))
            print(f"  N={n:2d}: " + "  |  ".join(line))
        print("Test 2, one-shot insertion:")
        base_n = 32 if r == 54 else 16
        nf = agg("insert", r, base_n, "new_fact_full", "sdm")[0]
        print(f"  new fact retrieved at once (sdm) {nf:.3f}; knn_code {agg('insert', r, base_n, 'new_fact_full', 'knn_code')[0]:.3f}")
        for c in ("full", "keep50"):
            print(f"  old items, cue {c}: sdm {agg('insert', r, base_n, f'old_{c}_before', 'sdm')[0]:.3f} -> "
                  f"{agg('insert', r, base_n, f'old_{c}_after', 'sdm')[0]:.3f}; knn_code "
                  f"{agg('insert', r, base_n, f'old_{c}_before', 'knn_code')[0]:.3f} -> {agg('insert', r, base_n, f'old_{c}_after', 'knn_code')[0]:.3f}")
        print("Test 3, delete (one item per theme) and update:")
        for name in ("recall_before", "recall_after", "unique_recall_before", "unique_recall_after", "mates_hit_before", "mates_hit_after"):
            print(f"  delete {name}: {agg('delete', r, base_n, name, 'sdm')[0]:.3f}")
        for name in ("write_only_old_to_old", "write_only_new_to_new", "delete_write_old_to_new", "delete_write_new_to_new"):
            print(f"  update {name}: {agg('update', r, base_n, name, 'sdm')[0]:.3f}")
        print(f"  old/new code overlap (shared bits / w): {agg('update', r, base_n, 'old_new_code_overlap', '-')[0]:.3f}")

    write_manifest(csv_path, "e15_associative_tests", {
        "vector_dim": N_DIM, "num_locations": L, "r_values": R_VALUES, "seeds": args.seeds,
        "load_n": LOAD_N, "embedding_model": model, "measured_cohesion": round(gamma_hat, 4),
        "address_weight": ctx.w, "pattern_weight": ctx.w, "enforce_min_activation": False,
        "read": "default (weighted)", "methods": ["sdm", "knn_code", "knn_emb"],
    }, seconds)


if __name__ == "__main__":
    main()
