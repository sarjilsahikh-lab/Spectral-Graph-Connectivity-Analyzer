
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math_engine.spectral_analysis import spectral_analysis

# Laplacian matrix of graph: 0 -- 1 -- 2
L = [
    [1, -1, 0],
    [-1, 2, -1],
    [0, -1, 1]
]

result = spectral_analysis(L)

print("Eigenvalues:", result["eigenvalues"])
print("Connected Components:", result["component_count"])
print("Second Smallest Eigenvalue:",
      result["second_smallest_eigenvalue"])
print("Fiedler Vector:", result["fiedler_vector"])
print("Group 1:", result["group_1"])
print("Group 2:", result["group_2"])

assert result["component_count"] == 1
assert len(result["eigenvalues"]) == 3
assert result["second_smallest_eigenvalue"] > 0
assert len(result["group_1"]) > 0
assert len(result["group_2"]) > 0

print("\nALL SPECTRAL TESTS PASSED!")
