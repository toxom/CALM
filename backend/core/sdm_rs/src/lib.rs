// sdm_core: Rust engine for the R3 clustered-SDM capacity/interference experiments.
//
// NOT YET COMPILED — no rustc/cargo available in the environment this was
// written in. Written carefully against pyo3 0.22's Bound<'py, T> API, but
// budget one pass of `cargo build` error-fixing before trusting it.
//
// Scope (maps to the paper):
//   - clustered address generation                  -> Section 3.1
//   - Hamming distance via popcount                  -> Section 2.3
//   - Monte Carlo activation-overlap estimator        -> Activation-Overlap Lemma (5.1)
//   - intra/cross-cluster interference estimates      -> Interference Bound Theorem (5.2)
//   - regime classification + grid sweep              -> Phase Diagram Theorem (6.4) / Section 7

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Binomial, Distribution, Hypergeometric};
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;

/// log(C(n, k)), stable for large n via ln_gamma.
fn log_binom(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
}

/// Precomputed categorical sampler over k = 0..=r, weighted by C(n,k)
/// (i.e. Binomial(n, 0.5) truncated to [0, r]). Used to draw a uniformly
/// random point from a Hamming ball B_r(x) without enumerating it.
struct TruncatedBinomialSampler {
    cdf: Vec<f64>, // cumulative, length r+1, cdf[r] == 1.0
}

impl TruncatedBinomialSampler {
    fn new(n: u64, r: u64) -> Self {
        let logs: Vec<f64> = (0..=r).map(|k| log_binom(n, k)).collect();
        let max_log = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = logs.iter().map(|l| (l - max_log).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut cdf = Vec::with_capacity(weights.len());
        let mut acc = 0.0;
        for w in &weights {
            acc += w / total;
            cdf.push(acc);
        }
        // Guard against floating point drift.
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        TruncatedBinomialSampler { cdf }
    }

    fn sample(&self, rng: &mut impl Rng) -> u64 {
        let u: f64 = rng.gen();
        match self.cdf.binary_search_by(|v| v.partial_cmp(&u).unwrap()) {
            Ok(idx) => idx as u64,
            Err(idx) => idx.min(self.cdf.len() - 1) as u64,
        }
    }
}

/// Monte Carlo estimate of |B_r(x) ∩ B_r(y)| / |B_r(x)| for two points at
/// fixed Hamming distance d apart in {0,1}^n, without materializing any
/// bit vectors:
///
///   1. Sample k ~ TruncatedBinomial(n, r)   -- weight of z's activation ball
///   2. Sample m ~ Hypergeometric(n, d, k)   -- overlap of z's 1-bits with y's 1-bits
///   3. dist(z, y) = d + k - 2m
///   4. count z as "in B_r(y)" iff dist(z, y) <= r
///
/// This is the empirical counterpart to the Activation-Overlap Lemma (5.1).
fn estimate_overlap_fraction(n: u64, d: u64, r: u64, samples: u64, seed: u64) -> f64 {
    if d == 0 {
        return 1.0; // identical points: full self-overlap
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let sampler = TruncatedBinomialSampler::new(n, r);
    let mut hits: u64 = 0;

    for _ in 0..samples {
        let k = sampler.sample(&mut rng);
        // Hypergeometric(population, successes-in-population, draws)
        let hyper = match Hypergeometric::new(n, d.min(n), k) {
            Ok(h) => h,
            Err(_) => continue,
        };
        let m = hyper.sample(&mut rng);
        let dist_zy = (d as i64 + k as i64 - 2 * m as i64).unsigned_abs();
        if dist_zy <= r {
            hits += 1;
        }
    }
    hits as f64 / samples as f64
}

/// Expected pairwise Hamming distance between two addresses drawn from the
/// same cluster, each generated as center XOR independent per-bit flip with
/// probability `flip_prob`. Each bit differs between the two draws with
/// probability 2*flip_prob*(1-flip_prob), so distance ~ Binomial(n, that).
/// This is the intra-cluster density parameter delta_c (Section 4.2).
fn intra_cluster_distance_param(flip_prob: f64) -> f64 {
    2.0 * flip_prob * (1.0 - flip_prob)
}

/// Average activation-overlap fraction between two same-cluster items,
/// integrating the Monte Carlo overlap estimator against the intra-cluster
/// distance distribution instead of a single fixed d. This is the empirical
/// counterpart to the Interference Bound Theorem's within-cluster term (5.2).
fn intra_cluster_interference(n: u64, flip_prob: f64, r: u64, samples: u64, seed: u64) -> f64 {
    let p = intra_cluster_distance_param(flip_prob);
    let dist = match Binomial::new(n, p) {
        Ok(d) => d,
        Err(_) => return 0.0,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let trials = 64.max(samples / 64); // outer draws of d, inner MC per d
    let inner_samples = (samples / trials).max(50);

    let mut total = 0.0;
    for t in 0..trials {
        let d = dist.sample(&mut rng) as u64;
        total += estimate_overlap_fraction(n, d, r, inner_samples, seed.wrapping_add(t + 1));
    }
    total / trials as f64
}

/// Cross-cluster contamination estimate: activation overlap between items
/// whose cluster centers are `separation` apart, with combined intra-cluster
/// jitter from both clusters' flip_prob folded into an effective distance
/// spread. This is the empirical counterpart to the Interference Bound
/// Theorem's cross-cluster term (5.2), and the input to the
/// stable/blending/contamination boundary (Section 6).
fn cross_cluster_interference(
    n: u64,
    separation: u64,
    flip_prob: f64,
    r: u64,
    samples: u64,
    seed: u64,
) -> f64 {
    // Effective distance between two cluster members is approximately the
    // center separation plus independent jitter from each cluster's spread;
    // we approximate the jitter contribution via the same intra-cluster
    // distance parameter, applied around the fixed separation.
    let jitter_p = intra_cluster_distance_param(flip_prob);
    let jitter_n = n.min(separation.max(1) * 4); // bound jitter support near d
    let jitter_dist = match Binomial::new(jitter_n, jitter_p) {
        Ok(d) => d,
        Err(_) => {
            return estimate_overlap_fraction(n, separation, r, samples, seed);
        }
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let trials = 32.max(samples / 128);
    let inner_samples = (samples / trials).max(50);

    let mut total = 0.0;
    for t in 0..trials {
        let jitter = jitter_dist.sample(&mut rng) as i64 - (jitter_n as i64 * jitter_p as i64) / 2;
        let d = (separation as i64 + jitter).max(0).min(n as i64) as u64;
        total += estimate_overlap_fraction(n, d, r, inner_samples, seed.wrapping_add(t + 1));
    }
    total / trials as f64
}

/// Four-way regime classifier (Section 6): compares intra-cluster and
/// cross-cluster overlap fractions against two thresholds. Checks for the
/// -1.0 "insufficient data" sentinel FIRST — without this check, a -1.0
/// would fall through the else branch and get silently mislabeled "stable",
/// which is a fabricated answer, not a measurement. This is a first,
/// deliberately simple boundary rule otherwise — replace stable_thresh/
/// contam_thresh with the closed-form boundary surfaces from the Phase
/// Diagram Theorem once those are finalized in the paper.
fn classify_regime(intra_overlap: f64, cross_overlap: f64, stable_thresh: f64, contam_thresh: f64) -> &'static str {
    if intra_overlap < 0.0 || cross_overlap < 0.0 {
        "insufficient_data"
    } else if cross_overlap >= contam_thresh {
        "contamination"
    } else if intra_overlap >= stable_thresh {
        "blending"
    } else {
        "stable"
    }
}

/// Exact mean and standard deviation of the Hamming distance between a
/// fixed-weight w_pattern data item and a fixed-weight w_addr address, both
/// independently-drawn uniform subsets of {0,1}^n (hypergeometric overlap).
/// Use this to CHOOSE r values that land in the actual meaningful activation
/// regime, rather than guessing — this distribution concentrates far more
/// tightly (std of a few units) than the earlier per-bit-independent model
/// assumed (std ~ sqrt(n*p*(1-p)), off by roughly 4x at these parameters),
/// so r has to be chosen much more precisely than for that model.
fn address_distance_stats(n: u64, w_addr: u64, w_pattern: u64) -> (f64, f64) {
    let n_f = (n as f64).max(1.0);
    let w_addr_f = w_addr as f64;
    let w_pattern_f = w_pattern as f64;
    let p = w_addr_f / n_f;
    let mean_overlap = w_pattern_f * p;
    let var_overlap = w_pattern_f * p * (1.0 - p) * (n_f - w_pattern_f) / (n_f - 1.0).max(1.0);
    let mean_dist = w_addr_f + w_pattern_f - 2.0 * mean_overlap;
    let var_dist = (4.0 * var_overlap).max(0.0);
    (mean_dist, var_dist.sqrt())
}

/// Draw from Binomial(n, p), returning 0 without panicking if n == 0
/// (rand_distr::Binomial can be picky about degenerate parameters).
fn sample_binomial_safe(n: u64, p: f64, rng: &mut impl Rng) -> u64 {
    if n == 0 {
        return 0;
    }
    match Binomial::new(n, p.clamp(0.0, 1.0)) {
        Ok(b) => b.sample(rng),
        Err(_) => 0,
    }
}

/// Monte Carlo estimate of activation-set overlap for SPARSE hard-location
/// addresses under the PER-BIT-INDEPENDENT Bernoulli(p_addr) assumption.
/// Kept as a reference/comparison model — NOT what matches CALM's real
/// addresses (see estimate_sparse_address_overlap_fixed_weight below for
/// that). Decomposes distance-to-x and distance-to-y into four independent
/// binomial contributions based on the four (x_i, y_i) bit-agreement
/// categories: n11 = |{i : x_i=1, y_i=1}|, n10 = |{i : x_i=1, y_i=0}|,
/// n01 = |{i : x_i=0, y_i=1}|, n00 = n - n11 - n10 - n01. At (1,1)/(0,0)
/// positions the address bit determines mismatch-with-x and mismatch-with-y
/// identically (same event). At (1,0)/(0,1) positions the two mismatch
/// events are complementary (exactly one fires).
fn estimate_sparse_address_overlap(
    n11: u64,
    n10: u64,
    n01: u64,
    n00: u64,
    p_addr: f64,
    r: u64,
    samples: u64,
    seed: u64,
) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut count_x = 0u64;
    let mut count_both = 0u64;

    for _ in 0..samples {
        let m11 = sample_binomial_safe(n11, 1.0 - p_addr, &mut rng);
        let m00 = sample_binomial_safe(n00, p_addr, &mut rng);
        let b10 = sample_binomial_safe(n10, 1.0 - p_addr, &mut rng); // contributes to dist_x
        let b01 = sample_binomial_safe(n01, p_addr, &mut rng); // contributes to dist_x

        let dist_x = m11 + m00 + b10 + b01;
        let dist_y = m11 + m00 + (n10 - b10) + (n01 - b01); // complements

        if dist_x <= r {
            count_x += 1;
            if dist_y <= r {
                count_both += 1;
            }
        }
    }

    if count_x == 0 {
        0.0
    } else {
        count_both as f64 / count_x as f64
    }
}

/// Draw from Hypergeometric(population, successes_in_population, draws),
/// returning 0 if degenerate (draws == 0 or population == 0).
fn sample_hypergeometric_safe(population: u64, successes: u64, draws: u64, rng: &mut impl Rng) -> u64 {
    if population == 0 || draws == 0 {
        return 0;
    }
    match Hypergeometric::new(population, successes.min(population), draws.min(population)) {
        Ok(h) => h.sample(rng),
        Err(_) => 0,
    }
}

/// FIXED-WEIGHT counterpart to estimate_sparse_address_overlap: models
/// addresses the way SparseDistributedMemory._generate_addresses actually
/// builds them — exactly w_addr positions chosen uniformly WITHOUT
/// replacement (np.random.choice(..., replace=False)), not per-bit
/// independent Bernoulli(p_addr). This matters: fixed-cardinality sampling
/// has substantially lower distance variance than independent-per-bit
/// sampling at the same mean (empirically confirmed: real address distances
/// had std ≈ 1.8–2.1, vs. ≈ 7.5 predicted by the Bernoulli-per-bit model —
/// enough to flip near-threshold predictions from ~68% overlap to ~100%).
///
/// The address's w_addr positions land in the four (x,y)-agreement
/// categories (n11, n10, n01, n00) according to a multivariate
/// hypergeometric distribution — sampled here via sequential conditional
/// hypergeometric draws (draw category-11 count from the full population,
/// then category-10 count from what remains, then category-01 count from
/// what remains; category-00 count is the deterministic remainder). This
/// exactly reproduces the joint distribution, no independence approximation.
fn estimate_sparse_address_overlap_fixed_weight(
    n: u64,
    w_addr: u64,
    n11: u64,
    n10: u64,
    n01: u64,
    n00: u64,
    r: u64,
    samples: u64,
    seed: u64,
) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut count_x = 0u64;
    let mut count_both = 0u64;

    for _ in 0..samples {
        // Sequential multivariate hypergeometric: draw w_addr items without
        // replacement from a population partitioned into (n11, n10, n01, n00).
        let k11 = sample_hypergeometric_safe(n, n11, w_addr, &mut rng);
        let remaining_after_11 = n - n11;
        let draws_after_11 = w_addr - k11;
        let k10 = sample_hypergeometric_safe(remaining_after_11, n10, draws_after_11, &mut rng);
        let remaining_after_10 = remaining_after_11 - n10;
        let draws_after_10 = draws_after_11 - k10;
        let k01 = sample_hypergeometric_safe(remaining_after_10, n01, draws_after_10, &mut rng);
        // k00 = draws_after_10 - k01, implied, not needed directly.

        let s_intersect_x = k11 + k10; // address positions that are also 1 in x
        let s_intersect_y = k11 + k01; // address positions that are also 1 in y

        let w_x = n11 + n10;
        let w_y = n11 + n01;

        // dist = |addr XOR pattern| = w_addr + w_pattern - 2*|addr ∩ pattern|
        let dist_x = (w_addr + w_x).saturating_sub(2 * s_intersect_x);
        let dist_y = (w_addr + w_y).saturating_sub(2 * s_intersect_y);

        if dist_x <= r {
            count_x += 1;
            if dist_y <= r {
                count_both += 1;
            }
        }
    }

    if count_x == 0 {
        // Zero samples ever landed within r of x — this is NOT the same as
        // "measured zero overlap". It means r is far enough from the true
        // activation regime (see address_distance_stats) that this sample
        // budget can't observe activation at all. Returning 0.0 here would
        // silently fabricate a "no overlap" answer; -1.0 signals "no data"
        // so callers (classify_regime, Python layer) can tell the
        // difference and not misreport it as a real measurement.
        -1.0
    } else {
        count_both as f64 / count_x as f64
    }
}

/// Given a target shared-ones fraction (cohesion) between a fixed-weight
/// w_data pattern and a same- or cross-cluster partner of EQUAL weight,
/// compute the exact (n11, n10, n01, n00) bit-agreement counts. n11 =
/// shared ones; n10 = n01 = leftover (non-shared) ones on each side, kept
/// equal so both patterns end up at weight w_data; n00 = remainder. This
/// directly parameterizes clustering in terms meaningful for fixed-weight
/// sparse data (what CALM's real patterns are), replacing the old
/// distance-sampling approach with one exact computation.
fn cohesion_to_counts(n: u64, w_data: u64, cohesion: f64) -> (u64, u64, u64, u64) {
    let n11 = (cohesion.clamp(0.0, 1.0) * w_data as f64).round() as u64;
    let n11 = n11.min(w_data);
    let leftover = w_data - n11;
    let n10 = leftover;
    let n01 = leftover;
    let used = n11 + n10 + n01;
    let n00 = n.saturating_sub(used);
    (n11, n10, n01, n00)
}

/// Intra-cluster interference (empirical counterpart to the Interference
/// Bound Theorem's within-cluster term, 5.2), built on the VALIDATED
/// fixed-weight address model rather than the uniform-cube approximation
/// the sweep used previously. `cohesion` is the fraction of a cluster
/// member's w_data ones inherited from the cluster center (1.0 = identical
/// item, 0.0 = fully independent sparse item) — this is the density
/// parameter delta_c of Section 4.2, reparameterized for fixed-weight data.
fn intra_cluster_interference_sparse(
    n: u64, w_data: u64, w_addr: u64, cohesion: f64, r: u64, samples: u64, seed: u64,
) -> f64 {
    let (n11, n10, n01, n00) = cohesion_to_counts(n, w_data, cohesion);
    estimate_sparse_address_overlap_fixed_weight(n, w_addr, n11, n10, n01, n00, r, samples, seed)
}

/// Cross-cluster contamination (empirical counterpart to the Interference
/// Bound Theorem's cross-cluster term, 5.2), fixed-weight version.
/// `cross_cohesion` plays the role of Section 4.2's separation parameter,
/// but as a shared-ones fraction rather than a raw Hamming distance —
/// well-separated clusters correspond to cross_cohesion near 0.
fn cross_cluster_interference_sparse(
    n: u64, w_data: u64, w_addr: u64, cross_cohesion: f64, r: u64, samples: u64, seed: u64,
) -> f64 {
    let (n11, n10, n01, n00) = cohesion_to_counts(n, w_data, cross_cohesion);
    estimate_sparse_address_overlap_fixed_weight(n, w_addr, n11, n10, n01, n00, r, samples, seed)
}

// ---------------------------------------------------------------------
// PyO3-exposed API
// ---------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (n, d, r, samples=20000, seed=0))]
fn overlap_fraction(n: u64, d: u64, r: u64, samples: u64, seed: u64) -> f64 {
    estimate_overlap_fraction(n, d, r, samples, seed)
}

/// Exact mean and std of the Hamming distance between a fixed-weight
/// w_pattern data item and a fixed-weight w_addr address (both independent
/// random subsets of {0,1}^n). Use this BEFORE choosing r_values for a
/// sweep — the fixed-weight distance distribution concentrates tightly
/// (std of only a few units at typical CALM parameters), so r has to be
/// chosen within roughly mean ± 4*std of this to see anything but a
/// trivial all-0 or all-1 result.
#[pyfunction]
fn address_distance_mean_std(n: u64, w_addr: u64, w_pattern: u64) -> (f64, f64) {
    address_distance_stats(n, w_addr, w_pattern)
}

/// Sparse-address counterpart to overlap_fraction, per-bit-independent
/// version. Kept for reference/comparison, but NOT what matches CALM's real
/// addresses — see sparse_address_overlap_fraction_fixed_weight below for
/// the exact match to _generate_addresses' actual (fixed-cardinality,
/// without-replacement) sampling.
#[pyfunction]
#[pyo3(signature = (n11, n10, n01, n00, p_addr, r, samples=50000, seed=0))]
fn sparse_address_overlap_fraction(
    n11: u64,
    n10: u64,
    n01: u64,
    n00: u64,
    p_addr: f64,
    r: u64,
    samples: u64,
    seed: u64,
) -> f64 {
    estimate_sparse_address_overlap(n11, n10, n01, n00, p_addr, r, samples, seed)
}

/// The correct model for CALM's real addresses: exactly w_addr positions
/// chosen without replacement (matches _generate_addresses exactly, not an
/// approximation of it). Callers compute n11/n10/n01/n00 from actual x, y
/// bit arrays, and w_addr from the SDM's known address weight
/// (int(vector_dim * target_sparsity), currently hardcoded to 0.03).
#[pyfunction]
#[pyo3(signature = (n, w_addr, n11, n10, n01, n00, r, samples=50000, seed=0))]
fn sparse_address_overlap_fraction_fixed_weight(
    n: u64,
    w_addr: u64,
    n11: u64,
    n10: u64,
    n01: u64,
    n00: u64,
    r: u64,
    samples: u64,
    seed: u64,
) -> f64 {
    estimate_sparse_address_overlap_fixed_weight(n, w_addr, n11, n10, n01, n00, r, samples, seed)
}

/// Run the full (cohesion, cross_cohesion, r) grid sweep and return a list
/// of dicts, one per grid point, with keys: cohesion, cross_cohesion, r,
/// intra_overlap, cross_overlap, regime. Grid points are evaluated in
/// parallel via rayon. Built on the VALIDATED fixed-weight sparse-address
/// model — cohesion/cross_cohesion are shared-ones fractions in [0,1], not
/// the raw Hamming distances the first version of this function used.
#[pyfunction]
#[pyo3(signature = (
    n, w_data, w_addr, cohesion_values, cross_cohesion_values, r_values,
    samples_per_point=20000, stable_thresh=0.05, contam_thresh=0.3, seed=0
))]
fn run_phase_sweep<'py>(
    py: Python<'py>,
    n: u64,
    w_data: u64,
    w_addr: u64,
    cohesion_values: Vec<f64>,
    cross_cohesion_values: Vec<f64>,
    r_values: Vec<u64>,
    samples_per_point: u64,
    stable_thresh: f64,
    contam_thresh: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyList>> {
    // Build the flat grid of (cohesion, cross_cohesion, r) index combinations.
    let mut grid: Vec<(usize, f64, f64, u64)> = Vec::new();
    let mut idx = 0usize;
    for &cohesion in &cohesion_values {
        for &cross_cohesion in &cross_cohesion_values {
            for &r in &r_values {
                grid.push((idx, cohesion, cross_cohesion, r));
                idx += 1;
            }
        }
    }

    // Release the GIL for the parallel numerical work, then reacquire to
    // build the Python return value.
    let results: Vec<(f64, f64, u64, f64, f64, &'static str)> = py.allow_threads(|| {
        grid.par_iter()
            .map(|&(i, cohesion, cross_cohesion, r)| {
                let point_seed = seed.wrapping_add(i as u64 * 7919 + 1);
                let intra = intra_cluster_interference_sparse(
                    n, w_data, w_addr, cohesion, r, samples_per_point, point_seed,
                );
                let cross = cross_cluster_interference_sparse(
                    n, w_data, w_addr, cross_cohesion, r, samples_per_point,
                    point_seed.wrapping_add(104729),
                );
                let regime = classify_regime(intra, cross, stable_thresh, contam_thresh);
                (cohesion, cross_cohesion, r, intra, cross, regime)
            })
            .collect()
    });

    let out = PyList::empty_bound(py);
    for (cohesion, cross_cohesion, r, intra, cross, regime) in results {
        let d = PyDict::new_bound(py);
        d.set_item("cohesion", cohesion)?;
        d.set_item("cross_cohesion", cross_cohesion)?;
        d.set_item("r", r)?;
        d.set_item("intra_overlap", intra)?;
        d.set_item("cross_overlap", cross)?;
        d.set_item("regime", regime)?;
        out.append(d)?;
    }
    Ok(out)
}

#[pymodule]
fn sdm_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(overlap_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(address_distance_mean_std, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_address_overlap_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_address_overlap_fraction_fixed_weight, m)?)?;
    m.add_function(wrap_pyfunction!(run_phase_sweep, m)?)?;
    Ok(())
}
