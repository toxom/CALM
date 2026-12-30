# Patch: backend/utils/SDMPreMark.py

Add this function anywhere alongside the other `run_*`/`test_*` functions
(after `test_sparse_only()` is a natural spot):

```python
def run_phase_diagram_sweep():
    """
    Run the clustered-SDM phase diagram sweep (R3 paper, Section 7) via the
    sdm_core Rust extension, and write results using the same organized
    CSV convention as the other benchmark modes.
    """
    try:
        import sdm_core
    except ImportError:
        print("sdm_core not built. From backend/core/sdm_rs run: maturin develop --release")
        return

    vector_dim = 1024
    rho_values = [0.01, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25]
    separation_values = [50, 100, 200, 350, 500]
    r_values = [20, 40, 60, 80, 100, 120]
    samples_per_point = 20000

    total_configs = len(rho_values) * len(separation_values) * len(r_values)
    print(f"Phase diagram sweep: {total_configs} grid points, "
          f"{samples_per_point} MC samples each")

    csv_output_path = get_csv_output_path("phase_diagram", "cluster_sweep")

    start_time = time.perf_counter()
    points = sdm_core.run_phase_sweep(
        n=vector_dim,
        rho_values=rho_values,
        separation_values=separation_values,
        r_values=r_values,
        samples_per_point=samples_per_point,
    )
    duration = time.perf_counter() - start_time
    print(f"Sweep complete in {duration:.1f}s ({total_configs} points)")

    with open(csv_output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["vector_dim", "rho", "separation", "r", "intra_overlap", "cross_overlap", "regime"]
        )
        for p in points:
            writer.writerow([
                vector_dim, p["rho"], p["separation"], p["r"],
                p["intra_overlap"], p["cross_overlap"], p["regime"],
            ])

    regime_counts = {}
    for p in points:
        regime_counts[p["regime"]] = regime_counts.get(p["regime"], 0) + 1
    print(f"Regime distribution: {regime_counts}")
```

Then update the CLI menu block at the bottom of the file:

```python
if len(sys.argv) > 1:
    mode = sys.argv[1]
else:
    print("Choose benchmark mode:")
    print("1. comprehensive - Full parameter sweep (long runtime)")
    print("2. focused - Reinforcement effect analysis (recommended)")
    print("3. critical - Critical radius mapping (precise)")
    print("4. compare - Dense vs Sparse comparison (quick)")
    print("5. validate - Confirm sparse encoding is working")
    print("6. phase_diagram - Clustered SDM phase diagram sweep (R3)")   # NEW
    choice = input("Enter choice (1/2/3/4/5/6): ").strip()               # updated
    mode = {"1": "comprehensive", "2": "focused", "3": "critical",
           "4": "compare", "5": "validate", "6": "phase_diagram"}.get(choice, "focused")  # updated
```

And the dispatch block:

```python
elif mode == "validate":
    print("DEBUG: Calling test_sparse_only()")
    test_sparse_only()
elif mode == "phase_diagram":                          # NEW
    print("DEBUG: Calling run_phase_diagram_sweep()")   # NEW
    run_phase_diagram_sweep()                            # NEW
else:
    print(f"DEBUG: Invalid mode '{mode}'. Running focused benchmark.")
    run_focused_benchmark()
```

No other imports needed — `csv`, `time`, and `get_csv_output_path` are
already defined in the file. Output lands in
`api/tests/SDMPreMark/phase_diagram/phase_diagram_001_cluster_sweep_<timestamp>.csv`,
consistent with `comprehensive/`, `focused/`, etc.
