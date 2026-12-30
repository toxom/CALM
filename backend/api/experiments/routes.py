import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
import logging

from .models import (
    PhaseSweepRequest,
    PhaseSweepResponse,
    PhaseSweepPoint,
    PhaseSweepFileList,
    BenchmarkResultsResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Matches SDMPreMark.py's get_csv_output_path("phase_diagram", ...) location.
PHASE_DIAGRAM_DIR = Path(__file__).parent.parent.parent / "api" / "tests" / "SDMPreMark" / "phase_diagram"

# Parent of all SDMPreMark test-type subdirectories (phase_diagram,
# capacity, multiscale, boundary_refine, ...). PHASE_DIAGRAM_DIR above is
# just one specific child of this.
BENCHMARK_BASE_DIR = Path(__file__).parent.parent.parent / "api" / "tests" / "SDMPreMark"


def _load_sdm_core():
    """Import sdm_core lazily so the API can start even if the Rust
    extension hasn't been built yet — the /phase-diagram routes will just
    404/500 with a clear message instead of crashing the whole app."""
    try:
        import sdm_core
        return sdm_core
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                "sdm_core extension not built. From backend/core/sdm_rs run: "
                "`maturin develop --release` inside the CALM venv."
            ),
        ) from e


def _try_numeric(value: str):
    """CSV values arrive as strings. Try int, then float, then leave as
    string (e.g. the 'regime' column, or 'insufficient_data'). Charting
    code on the frontend needs real numbers, not stringified ones."""
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _load_csv_as_response(path: Path) -> PhaseSweepResponse:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise HTTPException(status_code=404, detail=f"{path.name} is empty.")

    try:
        vector_dim = int(rows[0]["vector_dim"])
        w_data = int(rows[0]["w_data"])
        w_addr = int(rows[0]["w_addr"])
        points = [
            PhaseSweepPoint(
                cohesion=float(row["cohesion"]),
                cross_cohesion=float(row["cross_cohesion"]),
                r=int(row["r"]),
                intra_overlap=float(row["intra_overlap"]),
                cross_overlap=float(row["cross_overlap"]),
                regime=row["regime"],
            )
            for row in rows
        ]
    except (KeyError, ValueError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"{path.name} doesn't match the expected phase-diagram CSV schema: {e}",
        )

    return PhaseSweepResponse(
        success=True,
        vector_dim=vector_dim,
        w_data=w_data,
        w_addr=w_addr,
        num_points=len(points),
        points=points,
        message=f"Loaded from {path.name}",
    )


@router.get("/phase-diagram/list", response_model=PhaseSweepFileList)
async def list_phase_diagram_results():
    """List available phase-diagram sweep CSVs, most recent first. Always
    reports the resolved directory path — even on an empty/missing
    directory — since that's the fastest way to diagnose a 'not found':
    this path is computed relative to routes.py's own location, not the
    server process's working directory, so it's worth confirming it's what
    you expect rather than guessing."""
    if not PHASE_DIAGRAM_DIR.exists():
        return PhaseSweepFileList(directory=str(PHASE_DIAGRAM_DIR), exists=False, files=[])

    csv_files = sorted(
        PHASE_DIAGRAM_DIR.glob("phase_diagram_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    files = [
        {
            "filename": f.name,
            "modified": datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat(),
            "size_bytes": f.stat().st_size,
        }
        for f in csv_files
    ]
    return PhaseSweepFileList(directory=str(PHASE_DIAGRAM_DIR), exists=True, files=files)


@router.get("/phase-diagram/results", response_model=PhaseSweepResponse)
async def get_latest_phase_diagram_results():
    """Load the most recently generated phase-diagram sweep CSV (produced by
    `python SDMPreMark.py 6`) instead of recomputing live. Mirrors the
    existing GET /benchmark/results pattern (backend/api/tests/
    benchmark_results.py), extended with "latest file" lookup since sweep
    runs are numbered/timestamped rather than a single fixed filename."""
    if not PHASE_DIAGRAM_DIR.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Directory not found: {PHASE_DIAGRAM_DIR}. Run `python SDMPreMark.py 6` first.",
        )

    csv_files = sorted(PHASE_DIAGRAM_DIR.glob("phase_diagram_*.csv"), key=lambda p: p.stat().st_mtime)
    if not csv_files:
        raise HTTPException(
            status_code=404,
            detail=f"No phase_diagram_*.csv files in {PHASE_DIAGRAM_DIR}. Run `python SDMPreMark.py 6` first.",
        )

    latest = csv_files[-1]
    logger.info("PHASE SWEEP RESULTS LOADED (latest) | file=%s", latest.name)
    return _load_csv_as_response(latest)


@router.get("/phase-diagram/results/{filename}", response_model=PhaseSweepResponse)
async def get_phase_diagram_results_by_name(filename: str):
    """Load a specific sweep CSV by filename (from the /list endpoint)."""
    # Path(filename).name strips any directory components — this rejects
    # attempts to escape PHASE_DIAGRAM_DIR via "../" or an absolute path,
    # since the sanitized name won't match the original input.
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    path = PHASE_DIAGRAM_DIR / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"{safe_name} not found in {PHASE_DIAGRAM_DIR}.")

    logger.info("PHASE SWEEP RESULTS LOADED (by name) | file=%s", safe_name)
    return _load_csv_as_response(path)


@router.post("/phase-diagram/run", response_model=PhaseSweepResponse)
async def run_phase_diagram_sweep(req: PhaseSweepRequest):
    """Run the (cohesion, cross_cohesion, r) grid sweep and return per-point
    regime classifications, per the Phase Diagram Theorem (Section 6) of R3.
    Built on the validated fixed-weight sparse-address model."""
    sdm_core = _load_sdm_core()
    w_data = req.w_data if req.w_data is not None else round(req.vector_dim * 0.03)
    w_addr = req.w_addr if req.w_addr is not None else round(req.vector_dim * 0.03)
    try:
        raw_points = sdm_core.run_phase_sweep(
            n=req.vector_dim,
            w_data=w_data,
            w_addr=w_addr,
            cohesion_values=req.cohesion_values,
            cross_cohesion_values=req.cross_cohesion_values,
            r_values=req.r_values,
            samples_per_point=req.samples_per_point,
            stable_thresh=req.stable_thresh,
            contam_thresh=req.contam_thresh,
            seed=req.seed,
        )
        points = [PhaseSweepPoint(**p) for p in raw_points]

        logger.info(
            "PHASE SWEEP | n=%d w_data=%d w_addr=%d grid=%d points regimes=%s",
            req.vector_dim, w_data, w_addr,
            len(points),
            {r: sum(1 for p in points if p.regime == r) for r in ("stable", "blending", "contamination", "insufficient_data")},
        )

        return PhaseSweepResponse(
            success=True,
            vector_dim=req.vector_dim,
            w_data=w_data,
            w_addr=w_addr,
            num_points=len(points),
            points=points,
            message="Sweep complete",
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("PHASE SWEEP FAILED | vector_dim=%s", req.vector_dim)
        raise HTTPException(status_code=500, detail="Phase diagram sweep failed")


@router.get("/benchmark/list", response_model=PhaseSweepFileList)
async def list_benchmark_files(test_type: str):
    """List CSVs for any SDMPreMark test_type (capacity, multiscale,
    boundary_refine, phase_diagram, ...), most recent first. Generic
    counterpart to /phase-diagram/list -- same response shape, reused
    rather than duplicated per test type."""
    test_dir = BENCHMARK_BASE_DIR / test_type
    if not test_dir.exists():
        return PhaseSweepFileList(directory=str(test_dir), exists=False, files=[])

    csv_files = sorted(test_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    files = [
        {
            "filename": f.name,
            "modified": datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat(),
            "size_bytes": f.stat().st_size,
        }
        for f in csv_files
    ]
    return PhaseSweepFileList(directory=str(test_dir), exists=True, files=files)


@router.get("/benchmark/results", response_model=BenchmarkResultsResponse)
async def get_benchmark_results(test_type: str, filename: str):
    """Load one CSV from a given test_type subdirectory as generic
    (columns, rows) JSON -- no per-experiment Pydantic schema required, so
    new experiment scripts (capacity_experiment.py, boundary_refine.py, ...)
    don't each need a matching typed route before their results are
    viewable from the UI."""
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    path = BENCHMARK_BASE_DIR / test_type / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"{safe_name} not found in {test_type}.")

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = [{k: _try_numeric(v) for k, v in row.items()} for row in reader]

    logger.info("BENCHMARK RESULTS LOADED | test_type=%s file=%s rows=%d", test_type, safe_name, len(rows))
    return BenchmarkResultsResponse(success=True, columns=columns, rows=rows, message=f"Loaded from {safe_name}")