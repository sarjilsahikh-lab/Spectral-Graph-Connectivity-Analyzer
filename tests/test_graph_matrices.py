
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math_engine.graph_matrices import (
    adjacency_matrix,
    degree_matrix,
    laplacian_matrix
)

# Three nodes: 0 -- 1 -- 2
edges = [(0, 1), (1, 2)]

A = adjacency_matrix(3, edges)
D = degree_matrix(A)
L = laplacian_matrix(D, A)

print("Adjacency Matrix:")
print(A)

print("\nDegree Matrix:")
print(D)

print("\nLaplacian Matrix:")
print(L)

assert A == [
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
]

assert D == [
    [1, 0, 0],
    [0, 2, 0],
    [0, 0, 1]
]

assert L == [
    [1, -1, 0],
    [-1, 2, -1],
    [0, -1, 1]
]

print("\nALL TESTS PASSED!")
