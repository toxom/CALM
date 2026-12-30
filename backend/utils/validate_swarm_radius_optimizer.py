# backend/utils/validate_swarm_radius_optimizer.py
"""
Validation for SwarmRadiusOptimizer against real multi-agent SDM
scenarios. RadiusOptimizer's metric bug (see radius_optimizer.py's
module docstring) was fixed by switching the default metric to
ACTIVE_BIT_RECALL; SwarmRadiusOptimizer calls through
RadiusOptimizer._evaluate_radius internally, so it inherits the fix
automatically -- but that had never been exercised end-to-end against
real agents, only reasoned about. This script does that.

Uses a small toy configuration (vector_dim=256), not the dissertation's
validated w=31/n=1024 convention -- this is testing the OPTIMIZER's
logic/correctness, not re-deriving capacity results. The swarm methods
hardcode a brute-force search over (1, vector_dim // 2) per agent
internally, which would be slow to validate at vector_dim=1024.

Tests all three code paths in SwarmRadiusOptimizer.optimize_radius_across_swarm:
  - SWARM_CONSENSUS: iterative consensus among agents' own proposals
  - HIERARCHICAL_SEARCH: local group consensus, then global consensus of leaders
  - anything else (here, BRUTE_FORCE is passed as the swarm strategy):
    falls through to _individual_then_average_optimization

A single-agent brute-force optimization (already validated in the prior
session) is run first as a REFERENCE radius -- if all three swarm
methods land at or near that same reference radius despite each agent
having independently-random hard-location addresses (memory.py's
address generation is unseeded), that's good evidence the swarm
aggregation logic is doing something sensible, not just returning
noise.

Usage:
    python validate_swarm_radius_optimizer.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from core.sdm.memory import SparseDistributedMemory  # noqa: E402
from core.sdm.cluster_utils import generate_reference_pattern  # noqa: E402
from core.sdm.optimization.radius_optimizer import (  # noqa: E402
    RadiusOptimizer, SwarmRadiusOptimizer, OptimizationStrategy, PerformanceMetric,
)


def build_toy_agents(n_agents: int, vector_dim: int, num_locations: int) -> list:
    """Each agent gets its own independent random hard-location address
    draw (memory.py's _generate_addresses uses unseeded global
    np.random) -- deliberately not shared, since that's the realistic
    swarm scenario this optimizer is meant to handle."""
    return [
        SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations,
                                 access_radius=vector_dim // 4, enforce_min_activation=False)
        for _ in range(n_agents)
    ]


def main():
    rng = np.random.default_rng(0)
    vector_dim, num_locations, w = 256, 300, 8  # ~3% sparsity, matching the w/n ratio convention at toy scale
    n_agents = 4
    n_patterns = 5

    patterns = [generate_reference_pattern(vector_dim, w, rng) for _ in range(n_patterns)]

    print(f"Toy config: vector_dim={vector_dim}, num_locations={num_locations}, w={w}, "
          f"{n_agents} agents, {n_patterns} patterns\n")

    # --- Reference: single-agent brute-force optimum, corrected metric ---
    print("=== Reference: single-agent brute-force (ACTIVE_BIT_RECALL) ===")
    ref_agent = SparseDistributedMemory(vector_dim=vector_dim, num_locations=num_locations,
                                         access_radius=vector_dim // 4, enforce_min_activation=False)
    ref_optimizer = RadiusOptimizer(strategy=OptimizationStrategy.BRUTE_FORCE)
    ref_result = ref_optimizer.optimize_single_agent(
        ref_agent, patterns, metric=PerformanceMetric.ACTIVE_BIT_RECALL,
        radius_range=(1, vector_dim // 2),
    )
    print(f"reference_optimal_radius={ref_result['optimal_radius']}  "
          f"score={ref_result['best_score']:.4f}\n")

    # --- SWARM_CONSENSUS ---
    print("=== SwarmRadiusOptimizer: SWARM_CONSENSUS ===")
    agents = build_toy_agents(n_agents, vector_dim, num_locations)
    swarm_opt = SwarmRadiusOptimizer(OptimizationStrategy.SWARM_CONSENSUS)
    consensus_result = swarm_opt.optimize_radius_across_swarm(
        agents, patterns, metric=PerformanceMetric.ACTIVE_BIT_RECALL,
    )
    print(f"consensus_radius={consensus_result['consensus_radius']}  "
          f"iterations={consensus_result['iterations']}  "
          f"final_proposals={consensus_result['final_proposals']}\n")

    # --- HIERARCHICAL_SEARCH ---
    print("=== SwarmRadiusOptimizer: HIERARCHICAL_SEARCH ===")
    agents_h = build_toy_agents(n_agents, vector_dim, num_locations)
    hier_opt = SwarmRadiusOptimizer(OptimizationStrategy.HIERARCHICAL_SEARCH)
    hier_result = hier_opt.optimize_radius_across_swarm(
        agents_h, patterns, metric=PerformanceMetric.ACTIVE_BIT_RECALL,
    )
    print(f"hierarchical_radius={hier_result['hierarchical_radius']}  "
          f"cluster_results={hier_result['cluster_results']}\n")

    # --- Fallback: individual-then-average (any strategy other than the two above) ---
    print("=== SwarmRadiusOptimizer: fallback (_individual_then_average_optimization) ===")
    agents_f = build_toy_agents(n_agents, vector_dim, num_locations)
    fallback_opt = SwarmRadiusOptimizer(OptimizationStrategy.BRUTE_FORCE)  # not consensus/hierarchical -> fallback path
    fallback_result = fallback_opt.optimize_radius_across_swarm(
        agents_f, patterns, metric=PerformanceMetric.ACTIVE_BIT_RECALL,
    )
    print(f"average_radius={fallback_result['average_radius']}  "
          f"individual_radii={fallback_result['individual_radii']}\n")

    # --- Summary ---
    print("=== Summary ===")
    print(f"reference (single agent):     {ref_result['optimal_radius']}")
    print(f"swarm consensus:               {consensus_result['consensus_radius']}")
    print(f"hierarchical:                  {hier_result['hierarchical_radius']}")
    print(f"individual-then-average:       {fallback_result['average_radius']}")
    spread = max(
        ref_result['optimal_radius'], consensus_result['consensus_radius'],
        hier_result['hierarchical_radius'], fallback_result['average_radius'],
    ) - min(
        ref_result['optimal_radius'], consensus_result['consensus_radius'],
        hier_result['hierarchical_radius'], fallback_result['average_radius'],
    )
    print(f"\nspread across all four methods: {spread} radius units "
          f"(small spread despite each agent's independently-random addresses "
          f"is the sanity check this script exists to run)")


if __name__ == "__main__":
    main()