"""E-13: real sentence embeddings against the exact independent-pattern theory.

Prediction for the recall of N unrelated items in one memory (no fitted parameter):
  p_r, O from the exact sums of e01_exact_overlap, n11 ~ Hypergeometric(n - w, w, w) (two
  independent weight-w patterns), q = w / (n - w), H ~ Binomial(L, p_r) activated locations,
  recall(H) = Phi(SNR(H)) with the E-10 mean and variance (0 when H = 0, a read of nothing).
  Part A (retrospective, old runs): address weight 30, pattern weight 31.
  Part B (current engine): address weight = pattern weight = 31, predictions fixed before the run.

Run from backend/:  python -m core.experiments.e13_real_embedding_theory
Compare a result:   python -m core.experiments.e13_real_embedding_theory --compare PATH.csv --wa 31 --n 30
"""
import argparse
import sys
from math import erf, exp, lgamma, log, sqrt
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "utils"))

from core.experiments.e01_exact_overlap import activation  # noqa: E402
from core.experiments.e03_crosstalk import hyp  # noqa: E402

N_DIM, L = 1024, 1000


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def predict(wa, w, r, n_items):
    dist = {k: hyp(N_DIM, w, w, k) for k in range(w + 1)}
    px = activation(N_DIM, wa, w, w, 0, r)[0]
    big_o = sum(p * activation(N_DIM, wa, w, w, k, r)[2] for k, p in dist.items())
    q = w / (N_DIM - w)
    if px <= 0:
        return px, 0.0, big_o, 0.0
    sd = sqrt(L * px * (1 - px))
    total = 0.0
    for h in range(max(1, int(L * px - 8 * sd)), min(L, int(L * px + 8 * sd) + 2) + 1):
        pb = exp(lgamma(L + 1) - lgamma(h + 1) - lgamma(L - h + 1) + h * log(px) + (L - h) * log(1 - px))
        mean = h * (1 - (n_items - 1) * big_o * (1 - 2 * q))
        var = (n_items - 1) * (h * big_o * (1 - big_o) + 4 * q * (1 - q) * h ** 2 * big_o ** 2)
        total += pb * (phi(mean / sqrt(var)) if var > 0 else float(mean > 0))
    return px, L * px, big_o, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wa", type=int, default=31)
    ap.add_argument("--w", type=int, default=31)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--compare", default=None)
    args = ap.parse_args()
    if args.compare:
        import csv
        with open(args.compare, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["item_count"]) == args.n]
        print(f"  r   H_pred  predicted  measured   diff   (address weight {args.wa}, pattern weight {args.w}, N = {args.n})")
        diffs = []
        for row in rows:
            r, rec = int(row["r"]), float(row["mean_active_recall"])
            _, h, _, p = predict(args.wa, args.w, r, args.n)
            diffs.append(abs(rec - p))
            print(f"{r:>4} {h:>8.1f} {p:>9.3f} {rec:>9.3f} {rec - p:>+7.3f}")
        print(f"radii within 0.10: {sum(x <= 0.10 for x in diffs)} of {len(diffs)}; largest difference {max(diffs):.3f}")
    else:
        print(f"address weight {args.wa}, pattern weight {args.w}, N = {args.n}")
        for r in range(47, 62):
            px, h, big_o, p = predict(args.wa, args.w, r, args.n)
            print(f"r={r}  H={h:7.1f}  O={big_o:.4f}  predicted recall {p:.3f}")


if __name__ == "__main__":
    main()
