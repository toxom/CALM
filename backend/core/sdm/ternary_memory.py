# backend/core/sdm/ternary_memory.py
"""
Balanced Ternary SDM using {-1, 0, +1} representation. More expressive
than binary -- captures negation naturally, intended as the vehicle for
the analogical/blending-as-feature retrieval experiment.

RECALIBRATED (this version). Two bugs fixed:

1. target_sparsity=0.05 default didn't match the w=31/n=1024 convention
   validated everywhere else in the codebase (memory.py, cluster_utils.py,
   capacity_experiment.py). Now defaults to 31/1024 exactly.

2. _ternary_distance only compared positions where the ADDRESS was
   non-zero, ignoring the query's own non-zero positions entirely. This
   caps the maximum possible distance at the address's own active-bit
   count (~31 at the corrected sparsity, ~51 at the old default) instead
   of the full vector_dim=1024 -- confirmed empirically: distances for
   random pattern/address pairs clustered in just a 7-unit band
   (44-51 at the OLD n=1024,sparsity=0.05 config), giving almost no
   resolution to set a meaningful access_radius against, compared to
   binary's validated ~15-unit band over a much wider range.

   FIX: _ternary_distance is now a full, symmetric distance over ALL
   vector_dim positions (the natural 3-symbol generalization of binary
   Hamming distance: count positions where the two vectors disagree,
   full stop). For two independent random ternary patterns at sparsity
   p, expected mismatch probability is (1 - [(1-p)^2 + p^2/2]) per
   position; at p=31/1024=0.0303, expected distance is
   1024 * (1 - [(1-p)^2 + p^2/2]) =~ 60 -- almost exactly matching the
   validated binary convention (mean~58, std~1.8 at w=31/n=1024).
   Validate the actual empirical distribution (this file's __main__
   block) before trusting a specific access_radius band on a new
   deployment -- the calculation above is expected value, not a
   substitute for measurement.
"""
import numpy as np
from typing import Dict, Tuple

# Matches n=1024, w=31 exactly (31/1024, not the int()-truncated 0.03
# used elsewhere, which would give w=30 at this vector_dim -- avoids the
# rounding ambiguity by construction).
DEFAULT_TARGET_SPARSITY = 31 / 1024


class TernarySparseDistributedMemory:
    """
    Balanced Ternary SDM using {-1, 0, +1} representation
    More expressive than binary, captures negation naturally
    """
    
    def __init__(self, vector_dim=1024, num_locations=1000, access_radius=100,
                 target_sparsity=DEFAULT_TARGET_SPARSITY):
        self.vector_dim = vector_dim
        self.num_locations = num_locations
        self.access_radius = access_radius
        self.target_sparsity = target_sparsity
        
        # Ternary addresses: {-1, 0, +1}
        self.addresses = self._generate_ternary_addresses(target_sparsity=target_sparsity)
        
        # Memory stores ternary-weighted sums
        self.memory = np.zeros((num_locations, vector_dim), dtype=int)
        self.access_counts = np.zeros(num_locations, dtype=int)
        
        self.write_stats = []
        self.read_stats = []
    
    def _generate_ternary_addresses(self, target_sparsity=DEFAULT_TARGET_SPARSITY):
        """Generate sparse ternary addresses"""
        addresses = np.zeros((self.num_locations, self.vector_dim), dtype=int)
        
        for i in range(self.num_locations):
            # Number of non-zero elements
            num_nonzero = int(self.vector_dim * target_sparsity)
            
            if num_nonzero > 0:
                indices = np.random.choice(self.vector_dim, num_nonzero, replace=False)
                # Randomly assign -1 or +1
                values = np.random.choice([-1, 1], size=num_nonzero)
                addresses[i, indices] = values
        
        return addresses
    
    def _ternary_distance(self, v1, v2):
        """
        Full symmetric ternary distance: count of positions where v1 and
        v2 disagree, over the ENTIRE vector -- the natural 3-symbol
        generalization of binary Hamming distance. See module docstring
        for why this replaced the old address-masked comparison.
        """
        return int(np.sum(v1 != v2))
    
    def write(self, input_vector, strength=1):
        """
        Store ternary input_vector
        
        Args:
            input_vector: ternary numpy array {-1, 0, +1}
            strength: reinforcement strength
        """
        activated_locations = []
        
        for i, addr in enumerate(self.addresses):
            dist = self._ternary_distance(input_vector, addr)
            
            if dist <= self.access_radius:
                activated_locations.append(i)
                self.access_counts[i] += 1
                
                # Ternary reinforcement: add the pattern values directly
                self.memory[i] += input_vector * strength
        
        self.write_stats.append({
            'activated_locations': len(activated_locations),
            'activation_rate': len(activated_locations) / self.num_locations,
            'pattern_sparsity': np.mean(np.abs(input_vector) > 0)
        })
        
        return len(activated_locations)
    
    def read(self, query_vector):
        """
        Recall from ternary memory
        
        Args:
            query_vector: ternary numpy array {-1, 0, +1}
        Returns:
            output_vector: ternary numpy array {-1, 0, +1}
            confidence: retrieval confidence
        """
        activated_idxs = []
        distances = []
        
        for i, addr in enumerate(self.addresses):
            dist = self._ternary_distance(query_vector, addr)
            if dist <= self.access_radius:
                activated_idxs.append(i)
                distances.append(dist)
        
        if not activated_idxs:
            return np.zeros(self.vector_dim, dtype=int), 0.0
        
        # Weighted sum
        weights = np.array([1.0 / (1.0 + d) for d in distances])
        weights = weights / np.sum(weights)
        
        total = np.zeros(self.vector_dim)
        for idx, weight in zip(activated_idxs, weights):
            total += weight * self.memory[idx]
        
        # Ternary threshold: -1 if negative, +1 if positive, 0 if near zero
        output_vector = np.zeros(self.vector_dim, dtype=int)
        threshold = np.max(np.abs(total)) * 0.1  # 10% threshold
        output_vector[total > threshold] = 1
        output_vector[total < -threshold] = -1
        
        confidence = np.max(np.abs(total)) if len(total) > 0 else 0.0
        
        self.read_stats.append({
            'activated_locations': len(activated_idxs),
            'activation_rate': len(activated_idxs) / self.num_locations,
            'confidence': confidence,
            'avg_distance': np.mean(distances) if distances else float('inf')
        })
        
        return output_vector, confidence
    
    def get_memory_statistics(self):
        """Get memory statistics"""
        return {
            'memory_utilization': np.mean(self.access_counts > 0),
            'avg_access_count': np.mean(self.access_counts),
            'max_access_count': np.max(self.access_counts),
            'memory_magnitude': np.mean(np.abs(self.memory)),
            'write_stats': self.write_stats,
            'read_stats': self.read_stats
        }

def generate_ternary_vector(dim: int, sparsity: float = DEFAULT_TARGET_SPARSITY) -> np.ndarray:
    """Generate sparse ternary vector"""
    vector = np.zeros(dim, dtype=int)
    num_nonzero = int(dim * sparsity)
    
    if num_nonzero > 0:
        indices = np.random.choice(dim, num_nonzero, replace=False)
        values = np.random.choice([-1, 1], size=num_nonzero)
        vector[indices] = values
    
    return vector


if __name__ == "__main__":
    # Validation: measure the ACTUAL distance distribution at the
    # corrected sparsity/distance-metric combination, and find the
    # meaningful access_radius transition band empirically -- don't
    # trust the expected-value calculation in the module docstring
    # as a substitute for this.
    rng = np.random.default_rng(0)
    n, w_sparsity = 1024, DEFAULT_TARGET_SPARSITY

    mem = TernarySparseDistributedMemory(vector_dim=n, num_locations=1000,
                                          access_radius=n, target_sparsity=w_sparsity)
    pattern = generate_ternary_vector(n, sparsity=w_sparsity)

    dists = np.array([mem._ternary_distance(pattern, addr) for addr in mem.addresses])
    print(f"Distance distribution over {mem.num_locations} random addresses vs one pattern "
          f"(target_sparsity={w_sparsity:.4f}, expected ~31 active bits):")
    print(f"  min={dists.min()}  max={dists.max()}  mean={dists.mean():.1f}  std={dists.std():.2f}")
    print(f"  (compare to validated binary convention: mean~58, std~1.8 at w=31/n=1024)")

    print("\nActivation footprint across a range of candidate radii:")
    for r in [40, 45, 50, 55, 58, 60, 62, 65, 70, 75, 80]:
        activated = int(np.sum(dists <= r))
        print(f"  r={r:>3}  activated_locations={activated:>4} / {mem.num_locations}")

    print("\nBasic write/read sanity check at a few candidate radii:")
    for r in [55, 58, 60, 62, 65]:
        mem_r = TernarySparseDistributedMemory(vector_dim=n, num_locations=1000,
                                                access_radius=r, target_sparsity=w_sparsity)
        mem_r.write(pattern, strength=5)
        out, conf = mem_r.read(pattern)
        sign_recall = (
            np.mean(pattern[pattern != 0] == out[pattern != 0]) if np.any(pattern != 0) else float('nan')
        )
        print(f"  r={r:>3}  activated_on_write={mem_r.write_stats[-1]['activated_locations']:>4}  "
              f"sign_recall={sign_recall:.3f}  confidence={conf:.2f}")