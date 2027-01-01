import sys
from pathlib import Path
import csv
import json
import platform
import subprocess
import time
from itertools import product
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))
from core.sdm.memory import run_sdm_memory_test

# Parameter ranges
vector_dims = [32, 64, 128, 256, 512, 1024]
num_locations_list = [500, 1000, 3000, 5000, 8000]
access_radius_factors = [0.05, 0.1, 0.2, 0.4, 0.6, 0.78, 0.9]
reinforce_cycles = [1, 5, 10, 15, 30, 50, 100]

# Base output directory structure
BASE_OUTPUT_DIR = Path(__file__).parent.parent / "api" / "tests" / "SDMPreMark"

def _git_state():
    """Commit hash and whether the working tree has uncommitted changes."""
    here = Path(__file__).parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=here, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here, text=True, stderr=subprocess.DEVNULL).strip())
        return commit, dirty
    except Exception:
        return None, None


def write_manifest(csv_path, experiment, params, duration_s):
    """Write a .json manifest beside a result CSV: what produced it, with what."""
    import numpy
    try:
        from importlib.metadata import version
        sdm_core_version = version("sdm_core")
    except Exception:
        sdm_core_version = None
    commit, dirty = _git_state()
    params = dict(params)
    if "enforce_min_activation" not in params:
        # The floor of 3 activated locations props up small-r results (I-74), so a
        # manifest must say whether it was on; a missing entry is flagged.
        params["enforce_min_activation"] = "NOT RECORDED"
        print("WARNING: params did not record enforce_min_activation; manifest marks it NOT RECORDED")
    manifest = {
        "experiment": experiment,
        "csv": Path(csv_path).name,
        "commit": commit,
        "working_tree_dirty": dirty,
        "sdm_core_version": sdm_core_version,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "params": params,
        "seconds": round(duration_s, 1),
        "written": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path = Path(csv_path).with_suffix(".json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Manifest -> {manifest_path}")


PHASE_HEADER = ["vector_dim", "w_data", "w_addr", "cohesion", "cross_cohesion", "r",
                "intra_overlap", "cross_overlap", "regime"]
PHASE_COHESION = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0]
PHASE_CROSS_COHESION = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]
PHASE_SAMPLES = 20000


def get_csv_output_path(test_type: str, description: str = ""):
    """
    Generate organized CSV output path with incremental naming
    
    Args:
        test_type: Type of test (comprehensive, focused, critical, etc.)
        description: Optional description for the test
    
    Returns:
        Path: Full path to CSV file with incremental naming
    """
    # Create test-specific directory
    test_dir = BASE_OUTPUT_DIR / test_type
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate timestamp and find next available number
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Find highest existing test number
    existing_files = list(test_dir.glob(f"{test_type}_*.csv"))
    max_num = 0
    for file in existing_files:
        try:
            # Strip the (possibly multi-word) test_type prefix first, so
            # test_types containing underscores (e.g. "phase_diagram")
            # don't throw off the split — remainder looks like
            # "001_cluster_sweep_20260809_190022".
            remainder = file.stem[len(test_type) + 1:]
            num_str = remainder.split('_')[0]
            if num_str.isdigit():
                max_num = max(max_num, int(num_str))
        except (ValueError, IndexError):
            continue
    
    next_num = max_num + 1
    
    # Create filename with incremental number and timestamp
    if description:
        filename = f"{test_type}_{next_num:03d}_{description}_{timestamp}.csv"
    else:
        filename = f"{test_type}_{next_num:03d}_{timestamp}.csv"
    
    csv_path = test_dir / filename
    
    print(f"Output will be saved to: {csv_path}")
    return csv_path

def estimate_runtime():
    """Estimate total benchmark runtime"""
    total_configs = len(vector_dims) * len(num_locations_list) * len(access_radius_factors) * len(reinforce_cycles)
    avg_time_per_test = 0.5  # seconds (conservative estimate)
    total_time = total_configs * avg_time_per_test
    
    print(f"Total configurations: {total_configs}")
    print(f"Estimated runtime: {total_time/3600:.1f} hours")
    print(f"Consider running subsets for initial analysis\n")
    
    return total_configs

def run_comprehensive_benchmark():
    """Run full parameter sweep"""
    total_configs = estimate_runtime()
    
    csv_output_path = get_csv_output_path("comprehensive", "full_sweep")
    
    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "access_radius", 
            "reinforce", "match_ratio", "input_ones_count",
            "recalled_ones_count", "duration_seconds", 
            "radius_factor", "sparsity_ratio"
        ])

        config_count = 0
        for vector_dim, num_locations, factor, reinforce in product(
            vector_dims, num_locations_list, access_radius_factors, reinforce_cycles
        ):
            config_count += 1
            access_radius = max(1, int(vector_dim * factor))
            
            print(f"Config {config_count}/{total_configs}: dim={vector_dim}, "
                  f"locs={num_locations}, r={access_radius}, reinforce={reinforce}")
            
            start_time = time.perf_counter()
            result = run_sdm_memory_test(
                vector_dim=vector_dim,
                num_locations=num_locations,
                access_radius=access_radius,
                reinforce=reinforce
            )
            duration = time.perf_counter() - start_time

            summary = result.get("summary", {
                "match_ratio": result.get("match_ratio", None),
                "input_ones_count": sum(result.get("input_vector", [])),
                "recalled_ones_count": sum(result.get("recalled_vector", []))
            })
            
            sparsity_ratio = summary["input_ones_count"] / vector_dim if vector_dim > 0 else 0

            writer.writerow([
                vector_dim, num_locations, access_radius, reinforce,
                summary["match_ratio"],
                summary["input_ones_count"],
                summary["recalled_ones_count"],
                round(duration, 4),
                round(factor, 3),
                round(sparsity_ratio, 4)
            ])

            if config_count % 50 == 0:
                print(f"Progress: {config_count}/{total_configs} ({100*config_count/total_configs:.1f}%)")

def run_focused_benchmark():
    """Run targeted subsets for specific research questions"""
    
    focus_dims = [128, 512]
    focus_locations = [1000, 5000]
    focus_factors = [0.1, 0.4, 0.6]
    
    total_configs = len(focus_dims) * len(focus_locations) * len(focus_factors) * len(reinforce_cycles)
    print("Running focused reinforcement analysis...")
    print(f"Configurations: {total_configs}")
    
    csv_output_path = get_csv_output_path("focused", "reinforcement_analysis")
    
    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "num_locations", "access_radius", 
            "reinforce", "match_ratio", "input_ones_count",
            "recalled_ones_count", "duration_seconds", 
            "radius_factor", "sparsity_ratio", "performance_regime"
        ])

        config_count = 0
        for vector_dim, num_locations, factor, reinforce in product(
            focus_dims, focus_locations, focus_factors, reinforce_cycles
        ):
            config_count += 1
            access_radius = max(1, int(vector_dim * factor))
            
            start_time = time.perf_counter()
            result = run_sdm_memory_test(
                vector_dim=vector_dim,
                num_locations=num_locations,
                access_radius=access_radius,
                reinforce=reinforce
            )
            duration = time.perf_counter() - start_time

            summary = result.get("summary", {
                "match_ratio": result.get("match_ratio", None),
                "input_ones_count": sum(result.get("input_vector", [])),
                "recalled_ones_count": sum(result.get("recalled_vector", []))
            })
            
            sparsity_ratio = summary["input_ones_count"] / vector_dim if vector_dim > 0 else 0
            
            if factor < 0.3:
                regime = "under_activation"
            elif factor < 0.5:
                regime = "transition"
            else:
                regime = "over_activation"

            writer.writerow([
                vector_dim, num_locations, access_radius, reinforce,
                summary["match_ratio"],
                summary["input_ones_count"], 
                summary["recalled_ones_count"],
                round(duration, 4),
                round(factor, 3),
                round(sparsity_ratio, 4),
                regime
            ])

            if config_count % 25 == 0:
                print(f"Progress: {config_count}/{total_configs} ({100*config_count/total_configs:.1f}%)")
                
            print(f"Done: dim={vector_dim}, r={access_radius}, reinforce={reinforce}, "
                  f"match={summary['match_ratio']:.3f}")

def run_critical_radius_mapping():
    """Map critical radius more precisely across reinforcement levels"""
    
    print("Running critical radius mapping...")
    
    fine_factors = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
    test_dims = [64, 256, 1024]
    test_locations = [1000]
    
    total_configs = len(test_dims) * len(fine_factors) * 4
    print(f"Total configurations: {total_configs}")
    
    csv_output_path = get_csv_output_path("critical", "radius_mapping")
    
    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "access_radius", "radius_factor", "reinforce", 
            "match_ratio", "success_binary", "input_sparsity"
        ])

        config_count = 0
        for vector_dim in test_dims:
            for factor in fine_factors:
                for reinforce in [1, 10, 30, 100]:
                    config_count += 1
                    access_radius = max(1, int(vector_dim * factor))
                    
                    result = run_sdm_memory_test(
                        vector_dim=vector_dim,
                        num_locations=1000,
                        access_radius=access_radius,
                        reinforce=reinforce
                    )

                    summary = result.get("summary", {
                        "match_ratio": result.get("match_ratio", None),
                        "input_ones_count": sum(result.get("input_vector", []))
                    })
                    
                    success_binary = 1 if summary["match_ratio"] > 0.8 else 0
                    input_sparsity = summary["input_ones_count"] / vector_dim if vector_dim > 0 else 0

                    writer.writerow([
                        vector_dim, access_radius, round(factor, 3), reinforce,
                        summary["match_ratio"], success_binary, round(input_sparsity, 4)
                    ])
                    
                    print(f"Critical mapping {config_count}/{total_configs}: dim={vector_dim}, "
                          f"factor={factor:.3f}, reinforce={reinforce}, success={success_binary}")

def test_dense_vs_sparse():
    """Quick test to compare dense vs sparse encoding"""
    
    print("\n=== DENSE VS SPARSE ENCODING COMPARISON ===")
    
    test_configs = [
        {"vector_dim": 128, "radius_factor": 0.1},
        {"vector_dim": 128, "radius_factor": 0.4},
        {"vector_dim": 128, "radius_factor": 0.6},
        {"vector_dim": 256, "radius_factor": 0.4},
    ]
    
    csv_output_path = get_csv_output_path("comparison", "dense_vs_sparse")
    
    results = []
    
    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "radius_factor", "access_radius", "encoding_type",
            "match_ratio", "input_ones_count", "sparsity_ratio", "regime"
        ])
        
        for config in test_configs:
            vector_dim = config["vector_dim"]
            radius_factor = config["radius_factor"] 
            access_radius = max(1, int(vector_dim * radius_factor))
            
            print(f"\nTesting: dim={vector_dim}, radius_factor={radius_factor}")
            
            # Test current implementation (assuming it's using sparse encoding)
            try:
                current_result = run_sdm_memory_test(
                    vector_dim=vector_dim,
                    num_locations=1000,
                    access_radius=access_radius,
                    reinforce=30
                )
                current_match = current_result['summary']['match_ratio']
                current_ones = current_result['summary']['input_ones_count']
                current_sparsity = current_ones / vector_dim
                
                # Determine if this is sparse or dense based on sparsity
                encoding_type = "sparse" if current_sparsity < 0.1 else "dense"
                
                # Determine regime
                if radius_factor < 0.3:
                    regime = "under_activation"
                elif radius_factor < 0.5:
                    regime = "transition"
                else:
                    regime = "over_activation"
                
                writer.writerow([
                    vector_dim, radius_factor, access_radius, encoding_type,
                    current_match, current_ones, round(current_sparsity, 4), regime
                ])
                
                results.append({
                    'vector_dim': vector_dim,
                    'radius_factor': radius_factor,
                    'encoding_type': encoding_type,
                    'match_ratio': current_match,
                    'sparsity': current_sparsity
                })
                
                print(f"  {encoding_type.title()} ({current_sparsity*100:.1f}%): {current_match:.3f}")
                
            except Exception as e:
                print(f"Test failed: {e}")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    for r in results:
        regime = "under" if r['radius_factor'] < 0.3 else "transition" if r['radius_factor'] < 0.5 else "over"
        print(f"Dim {r['vector_dim']}, {regime}-activation: {r['encoding_type']} "
              f"({r['sparsity']*100:.1f}%) = {r['match_ratio']:.3f}")
    
    return results

def test_sparse_only():
    """Test to confirm we're using sparse encoding"""
    
    print("\n=== SPARSE ENCODING CONFIRMATION TEST ===")
    
    csv_output_path = get_csv_output_path("validation", "sparse_confirmation")
    
    test_cases = [
        {"vector_dim": 64, "radius_factor": 0.2},
        {"vector_dim": 128, "radius_factor": 0.3},
        {"vector_dim": 256, "radius_factor": 0.4},
        {"vector_dim": 512, "radius_factor": 0.5},
    ]
    
    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "vector_dim", "radius_factor", "access_radius", "match_ratio", 
            "input_ones_count", "actual_sparsity", "expected_performance"
        ])
        
        for case in test_cases:
            vector_dim = case["vector_dim"]
            radius_factor = case["radius_factor"]
            access_radius = max(1, int(vector_dim * radius_factor))
            
            result = run_sdm_memory_test(
                vector_dim=vector_dim,
                num_locations=1000,
                access_radius=access_radius,
                reinforce=30
            )
            
            summary = result['summary']
            actual_sparsity = summary['input_ones_count'] / vector_dim
            
            # If we're truly using sparse encoding, sparsity should be < 10%
            if actual_sparsity < 0.1:
                expected = "perfect_sparse"
                status = "✅ SPARSE"
            else:
                expected = "dense_with_threshold"
                status = "❌ DENSE"
            
            writer.writerow([
                vector_dim, radius_factor, access_radius, summary['match_ratio'],
                summary['input_ones_count'], round(actual_sparsity, 4), expected
            ])
            
            print(f"Dim {vector_dim}: {actual_sparsity*100:.1f}% sparsity, "
                  f"match={summary['match_ratio']:.3f} {status}")

def run_phase_diagram_sweep(seed=0):
    """
    Run the clustered-SDM phase diagram sweep (R3 paper, Section 7) via the
    sdm_core Rust extension, and write results using the same organized
    CSV convention as the other benchmark modes.

    Built on the validated fixed-weight sparse-address model (both data
    patterns and hard-location addresses modeled as fixed-cardinality
    sparse vectors, matching how this codebase actually generates them —
    see backend/core/experiments/validate_interference_empirical.py for
    the validation this is built on). cohesion/cross_cohesion are
    shared-ones fractions in [0,1], not raw Hamming distances. r_values are
    computed from the actual address-distance distribution (see below),
    not a fixed guess — that distribution concentrates far more tightly
    than earlier estimates assumed, so a blind range reliably misses the
    transition band entirely.
    """
    sweep = _phase_diagram_points(seed)
    if sweep is None:
        return
    params = sweep["params"]
    csv_output_path = get_csv_output_path("phase_diagram", "cluster_sweep")

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(PHASE_HEADER)
        writer.writerows(sweep["rows"])

    regime_counts = {}
    for p in sweep["points"]:
        regime_counts[p["regime"]] = regime_counts.get(p["regime"], 0) + 1
    print(f"Regime distribution: {regime_counts}")
    write_manifest(csv_output_path, "phase_diagram", {**params, "regime_counts": regime_counts},
                   sweep["seconds"])


def _phase_diagram_points(seed=0):
    """Run the n=1024 phase sweep and return points, CSV rows and parameters.
    Shared by run_phase_diagram_sweep and check_phase_diagram_reproduction so
    both use exactly the same grid, r-values and seed."""
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return None

    vector_dim = 1024
    w_data = round(vector_dim * 0.03)  # matches generate_sparse_vector's real default
    w_addr = round(vector_dim * 0.03)  # matches _generate_addresses' real default

    # r_values computed from the actual distance distribution, not guessed;
    # see core/experiments/smoke_test_phase_sweep.py for why.
    mean_dist, std_dist = sdm_core.address_distance_mean_std(n=vector_dim, w_addr=w_addr, w_pattern=w_data)
    r_values = sorted({round(mean_dist + k * std_dist) for k in [-4, -3, -2, -1, 0, 1, 2, 3, 4]})
    r_values = [r for r in r_values if r > 0]

    total_configs = len(PHASE_COHESION) * len(PHASE_CROSS_COHESION) * len(r_values)
    print(f"Phase diagram sweep: {total_configs} grid points, "
          f"{PHASE_SAMPLES} MC samples each, seed {seed}")
    print(f"n={vector_dim}, w_data={w_data}, w_addr={w_addr}")

    start_time = time.perf_counter()
    points = sdm_core.run_phase_sweep(
        n=vector_dim,
        w_data=w_data,
        w_addr=w_addr,
        cohesion_values=PHASE_COHESION,
        cross_cohesion_values=PHASE_CROSS_COHESION,
        r_values=r_values,
        samples_per_point=PHASE_SAMPLES,
        seed=seed,
    )
    seconds = time.perf_counter() - start_time
    print(f"Sweep complete in {seconds:.1f}s ({total_configs} points)")

    rows = [[vector_dim, w_data, w_addr, p["cohesion"], p["cross_cohesion"], p["r"],
             p["intra_overlap"], p["cross_overlap"], p["regime"]] for p in points]
    params = {
        "n": vector_dim, "w_data": w_data, "w_addr": w_addr,
        "cohesion_values": PHASE_COHESION, "cross_cohesion_values": PHASE_CROSS_COHESION,
        "r_values": r_values, "samples_per_point": PHASE_SAMPLES, "seed": seed,
        "stable_thresh": 0.05, "contam_thresh": 0.3,
    }
    return {"points": points, "rows": rows, "params": params, "seconds": seconds}


def check_phase_diagram_reproduction(seed=0, csv_path=None):
    """Rerun the phase sweep and compare it row by row with an existing result
    CSV (default: the newest one in phase_diagram/). Writes nothing."""
    if csv_path is None:
        candidates = sorted((BASE_OUTPUT_DIR / "phase_diagram").glob("phase_diagram_*.csv"))
        if not candidates:
            print("No existing phase_diagram CSV to compare with.")
            return
        csv_path = candidates[-1]
    print(f"Comparing a fresh sweep (seed {seed}) with {csv_path}")
    sweep = _phase_diagram_points(seed)
    if sweep is None:
        return
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        old_rows = list(reader)
    new_rows = [[str(v) for v in row] for row in sweep["rows"]]
    if header != PHASE_HEADER:
        print(f"Header differs: {header}")
    if len(old_rows) != len(new_rows):
        print(f"Row count differs: file {len(old_rows)}, fresh {len(new_rows)}")
    diffs = [(i, o, n) for i, (o, n) in enumerate(zip(old_rows, new_rows)) if o != n]
    if not diffs:
        print(f"IDENTICAL: all {len(new_rows)} rows match.")
    else:
        print(f"{len(diffs)} of {min(len(old_rows), len(new_rows))} rows differ. First 5:")
        for i, o, n in diffs[:5]:
            print(f"  row {i + 2}: file {o}\n         fresh {n}")


def run_multiscale_phase_sweep(seed=0):
    """
    Run the clustered-SDM phase diagram sweep at several vector dimensions
    to test whether the stable/blending/contamination transition structure
    is stable across scale (R3 paper, checklist item: multi-scale sweep),
    rather than a property specific to n=1024.
 
    Each scale gets its own r_values, computed from that scale's actual
    address-distance distribution via address_distance_mean_std — the
    transition band shifts with n, so a single r range across all scales
    would miss it at most of them (same reasoning as
    run_phase_diagram_sweep's r_values, just repeated per scale).
    """
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return
 
    # Scales to test. w derived at the same 3% target_sparsity used
    # elsewhere in this codebase (_generate_addresses, generate_sparse_vector),
    # so each scale stays comparable to the existing n=1024 result rather
    # than introducing a second free variable.
    scales = [512, 1024, 2048]
    cohesion_values = PHASE_COHESION
    cross_cohesion_values = PHASE_CROSS_COHESION
    samples_per_point = PHASE_SAMPLES
    scale_params = []
    sweep_start = time.perf_counter()
 
    csv_output_path = get_csv_output_path("multiscale", "phase_sweep")
 
    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["vector_dim", "w_data", "w_addr", "cohesion", "cross_cohesion", "r",
             "intra_overlap", "cross_overlap", "regime"]
        )
 
        for vector_dim in scales:
            w = round(vector_dim * 0.03)
 
            mean_dist, std_dist = sdm_core.address_distance_mean_std(n=vector_dim, w_addr=w, w_pattern=w)
            r_values = sorted({round(mean_dist + k * std_dist) for k in [-4, -3, -2, -1, 0, 1, 2, 3, 4]})
            r_values = [r for r in r_values if r > 0]
 
            total_configs = len(cohesion_values) * len(cross_cohesion_values) * len(r_values)
            print(f"Scale n={vector_dim}, w={w}: r_values={r_values} ({total_configs} grid points)")
 
            start_time = time.perf_counter()
            points = sdm_core.run_phase_sweep(
                n=vector_dim,
                w_data=w,
                w_addr=w,
                cohesion_values=cohesion_values,
                cross_cohesion_values=cross_cohesion_values,
                r_values=r_values,
                samples_per_point=samples_per_point,
                seed=seed,
            )
            duration = time.perf_counter() - start_time
            print(f"  done in {duration:.1f}s ({total_configs} points)")
            scale_params.append({"n": vector_dim, "w": w, "r_values": r_values})
 
            for p in points:
                writer.writerow([
                    vector_dim, w, w, p["cohesion"], p["cross_cohesion"], p["r"],
                    p["intra_overlap"], p["cross_overlap"], p["regime"],
                ])
 
            regime_counts = {}
            for p in points:
                regime_counts[p["regime"]] = regime_counts.get(p["regime"], 0) + 1
            print(f"  regime distribution: {regime_counts}")
 
    print(f"Multi-scale sweep complete -> {csv_output_path}")
    write_manifest(csv_output_path, "multiscale", {
        "scales": scale_params, "cohesion_values": cohesion_values,
        "cross_cohesion_values": cross_cohesion_values,
        "samples_per_point": samples_per_point, "seed": seed,
        "stable_thresh": 0.05, "contam_thresh": 0.3,
    }, time.perf_counter() - sweep_start)
 
if __name__ == "__main__":
    import sys
 
    if len(sys.argv) > 1:
        mode_map = {"1": "comprehensive", "2": "focused", "3": "critical",
                    "4": "compare", "5": "validate", "6": "phase_diagram",
                    "7": "multiscale", "8": "phase_check"}
        arg = sys.argv[1]
        mode = mode_map.get(arg, arg)
        choice = arg
    else:
        print("Choose benchmark mode:")
        print("1. comprehensive - Full parameter sweep (long runtime)")
        print("2. focused - Reinforcement effect analysis (recommended)")
        print("3. critical - Critical radius mapping (precise)")
        print("4. compare - Dense vs Sparse comparison (quick)")
        print("5. validate - Confirm sparse encoding is working")
        print("6. phase_diagram - Clustered SDM phase diagram sweep (R3)")
        print("7. multiscale - Phase diagram sweep across multiple (n,w) scales (R3)")
        print("8. phase_check - Rerun the phase sweep and compare with the newest saved CSV (writes nothing)")
        choice = input("Enter choice (1/2/3/4/5/6/7/8): ").strip()
        mode = {"1": "comprehensive", "2": "focused", "3": "critical",
                "4": "compare", "5": "validate", "6": "phase_diagram",
                "7": "multiscale", "8": "phase_check"}.get(choice, "focused")
 
    print(f"DEBUG: choice='{choice}' -> mode='{mode}'")
    print(f"Running {mode} benchmark...")
    print(f"Results will be organized in: {BASE_OUTPUT_DIR}")
 
    if mode == "comprehensive":
        print("DEBUG: Calling run_comprehensive_benchmark()")
        run_comprehensive_benchmark()
    elif mode == "focused":
        print("DEBUG: Calling run_focused_benchmark()")
        run_focused_benchmark()
    elif mode == "critical":
        print("DEBUG: Calling run_critical_radius_mapping()")
        run_critical_radius_mapping()
    elif mode == "compare":
        print("DEBUG: Calling test_dense_vs_sparse()")
        test_dense_vs_sparse()
    elif mode == "validate":
        print("DEBUG: Calling test_sparse_only()")
        test_sparse_only()
    elif mode == "phase_diagram":
        print("DEBUG: Calling run_phase_diagram_sweep()")
        run_phase_diagram_sweep()
    elif mode == "multiscale":
        print("DEBUG: Calling run_multiscale_phase_sweep()")
        run_multiscale_phase_sweep()
    elif mode == "phase_check":
        check_phase_diagram_reproduction()
    else:
        print(f"DEBUG: Invalid mode '{mode}'. Running focused benchmark.")
        run_focused_benchmark()
 
    print("Benchmark complete!")

