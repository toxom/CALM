from pydantic import BaseModel, Field
from typing import Any, Dict,List, Literal, Optional


class PhaseSweepRequest(BaseModel):
    """Parameters for a clustered-SDM phase-diagram sweep (R3 paper, Section 7).

    Built on the validated fixed-weight sparse-address model: both cluster
    data and hard-location addresses are modeled as fixed-cardinality sparse
    vectors (matching SparseDistributedMemory's real address generation and
    generate_sparse_vector's real data generation), not the uniform-cube
    approximation the first version of this sweep used.
    """
    vector_dim: int = Field(default=1024, ge=64, le=8192, description="n, Hamming space dimension")
    w_data: Optional[int] = Field(
        default=None, description="Data pattern weight (ones count). Defaults to round(vector_dim * 0.03)."
    )
    w_addr: Optional[int] = Field(
        default=None, description="Hard-location address weight (ones count). Defaults to round(vector_dim * 0.03)."
    )
    cohesion_values: List[float] = Field(
        ..., description="Intra-cluster shared-ones fractions to sweep, in [0,1] (density axis; 1.0 = identical items)"
    )
    cross_cohesion_values: List[float] = Field(
        ..., description="Cross-cluster shared-ones fractions to sweep, in [0,1] (separation axis; 0.0 = fully independent)"
    )
    r_values: List[int] = Field(
        ..., description="Access radii to sweep"
    )
    samples_per_point: int = Field(default=20000, ge=500, le=200000)
    stable_thresh: float = Field(default=0.05, ge=0.0, le=1.0)
    contam_thresh: float = Field(default=0.3, ge=0.0, le=1.0)
    seed: int = Field(default=0)

class BenchmarkResultsResponse(BaseModel):
    success: bool
    columns: List[str]
    rows: List[Dict[str, Any]]
    message: Optional[str] = None

class PhaseSweepPoint(BaseModel):
    cohesion: float
    cross_cohesion: float
    r: int
    intra_overlap: float
    cross_overlap: float
    regime: Literal["stable", "blending", "contamination", "insufficient_data"]


class PhaseSweepFileInfo(BaseModel):
    filename: str
    modified: str
    size_bytes: int


class PhaseSweepFileList(BaseModel):
    directory: str
    exists: bool
    files: List[PhaseSweepFileInfo]


class PhaseSweepResponse(BaseModel):
    success: bool
    vector_dim: int
    w_data: int
    w_addr: int
    num_points: int
    points: List[PhaseSweepPoint]
    message: Optional[str] = None
