# R3 validation + SDMPreMark integration

Second batch — builds on the r3_scaffold.zip from earlier (sdm_core Rust
crate + FastAPI experiments router + Svelte view). Do this batch's
validation step *before* trusting output from that scaffold's sweep.

## Order of operations

1. Build `sdm_core` if you haven't (`cd backend/core/sdm_rs && maturin develop --release`).
2. Run `python -m core.experiments.validate_overlap` from `backend/` —
   checks the Monte Carlo estimator against exact brute-force enumeration
   for small n (≤22). This is the correctness check for the *geometry*
   claim (does the estimator compute what it says it computes).
3. Run `python -m core.experiments.validate_interference_empirical` from
   `backend/` — checks that the geometry claim actually predicts recall
   degradation in your real `SparseDistributedMemory`. This is a different
   claim from step 2 and doesn't substitute for it: step 2 could pass while
   step 3 fails if the geometric model is right but doesn't capture
   something about how the real memory's write/read dynamics behave (e.g.
   weighted-by-inverse-distance reads, thresholding).
4. Only once both look reasonable, apply
   `backend/utils/SDMPreMark_phase_diagram.patch.md` to
   `backend/utils/SDMPreMark.py` and run `python SDMPreMark.py 6` (or
   interactively, option 6) for the full sweep, feeding
   `backend/api/experiments/routes.py` / the Svelte view from the earlier
   scaffold.

## What "reasonable" means at each step

- **Step 2**: max absolute error printed at the end. The script flags
  anything over 0.02 for 50,000 samples/point — if you see that, don't
  proceed to trusting sweep numbers; the sampler (truncated-binomial +
  hypergeometric composition in `lib.rs`) has a bug worth finding before it
  propagates into every downstream number.
- **Step 3**: no numeric pass/fail threshold — this one wants a human eye.
  Print both columns and check the *shape*: both `overlap_frac` (model) and
  `empirical_deg` (real SDM) should fall monotonically as distance grows and
  flatten near `d ≈ 2r`. A shape mismatch (not just a scale difference,
  those are expected since one is a bare geometric fraction and the other
  is match-ratio degradation) is the thing to chase.

## Honest caveats carried over

- Step 2's brute force only reaches n≤22; the actual sweep runs at n~1024.
  There's no independent ground truth at that scale in this scaffold — only
  Monte Carlo convergence (re-run with increasing `samples` and check the
  estimate stabilizes). If you want a true independent check at large n,
  the next thing to build would be a second, differently-derived estimator
  (e.g. a normal approximation to the exact hypergeometric-composition
  distribution) to compare against — not built here.
- Both validation scripts assume they're run from `backend/` as `python -m
  core.experiments.<script>`, matching the `sys.path.append` convention
  already used in `SDMPreMark.py`. Adjust if your actual working-directory
  convention differs.
