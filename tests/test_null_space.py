
import numpy as np
from math_engine.graph_matrices import (
    adjacency_matrix,
    degree_matrix,
    laplacian_matrix
)
from math_engine.null_space import laplacian_null_space

# Test 1: Two connected components
edges = [(0, 1), (2, 3)]
basis = laplacian_null_space(4, edges)

assert len(basis) == 2
assert basis[0] == [1, 1, 0, 0]
assert basis[1] == [0, 0, 1, 1]

# Test 2: No edges
basis_no_edges = laplacian_null_space(3, [])
assert len(basis_no_edges) == 3

# Test 3: Verify L × basis vector = 0
A = adjacency_matrix(4, edges)
D = degree_matrix(A)
L = laplacian_matrix(D, A)

for vector in basis:
    assert np.allclose(L @ np.array(vector), 0)

print("ALL NULL SPACE TESTS PASSED!")
