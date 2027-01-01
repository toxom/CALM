"""E-17 (I-58): is the exact activation overlap O(n11, r) non-decreasing in the radius r?

O(n11, r) = P(h activated by y | h activated by x) for a uniform hard location h in S_{n,w_a},
x and y in S_{n,w} sharing n11 bits (core.experiments.e01_exact_overlap.activation). The radius
enters only through m = ceil((w_a + w - r)/2), so r and r+1 give the same O when m is unchanged.
Claim tested: O(n11, r+1) >= O(n11, r) for all n11 and r; also monotone in n11 (I-26).
Grid: n 1024, w = w_a in {20, 31, 40}, n11 in 0..w, r in 0..2w+2. Tolerance 1e-12.

Run from backend/:  python -m core.experiments.e17_monotone_in_r
"""
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND))

from core.experiments.e01_exact_overlap import activation  # noqa: E402

N = 1024
TOL = 1e-12


def main():
    bad_r, bad_n, cells = [], [], 0
    for w in (20, 31, 40):
        table = {}
        for n11 in range(0, w + 1):
            for r in range(0, 2 * w + 3):
                table[(n11, r)] = activation(N, w, w, w, n11, r)[2]
        for n11 in range(0, w + 1):
            for r in range(0, 2 * w + 2):
                a, b = table[(n11, r)], table[(n11, r + 1)]
                cells += 1
                # O is undefined when nothing is activated (denominator 0); the engine returns 0
                if b < a - TOL:
                    bad_r.append((w, n11, r, a, b))
        for r in range(0, 2 * w + 3):
            for n11 in range(0, w):
                a, b = table[(n11, r)], table[(n11 + 1, r)]
                if b < a - TOL:
                    bad_n.append((w, n11, r, a, b))
    print(f"r-steps checked: {cells}; violations of monotone in r: {len(bad_r)}")
    for v in bad_r[:10]:
        print("  w %d n11 %d r %d -> %d: %.6f > %.6f" % (v[0], v[1], v[2], v[2] + 1, v[3], v[4]))
    print(f"violations of monotone in n11: {len(bad_n)}")
    for v in bad_n[:10]:
        print("  w %d n11 %d -> %d at r %d: %.6f > %.6f" % (v[0], v[1], v[1] + 1, v[2], v[3], v[4]))
    w = 31
    print("\nO(n11, r), w 31 (rows n11 0, 1, 9, 16, 28; columns r 50..64):")
    for n11 in (0, 1, 9, 16, 28):
        print("  n11 %2d: " % n11 + " ".join("%.3f" % activation(N, w, w, w, n11, r)[2] for r in range(50, 65)))


if __name__ == "__main__":
    main()
