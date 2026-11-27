
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math_engine.graph_matrices import (
    adjacency_matrix,
    degree_matrix,
    laplacian_matrix
)

from math_engine.spectral_analysis import spectral_analysis

from ds.graph_algorithms import (
    bfs_components,
    union_find_components
)


graphs = [
    ("Connected Chain", 4, [(0, 1), (1, 2), (2, 3)]),

    ("Triangle", 3, [(0, 1), (1, 2), (2, 0)]),

    ("Two Separate Pairs", 4, [(0, 1), (2, 3)]),

    ("No Edges", 4, []),

    ("Star Graph", 5, [(0, 1), (0, 2), (0, 3), (0, 4)])
]


print("\nFIVE GRAPH VALIDATION")
print("=" * 55)

for name, n, edges in graphs:

    A = adjacency_matrix(n, edges)
    D = degree_matrix(A)
    L = laplacian_matrix(D, A)

    result = spectral_analysis(L)

    bfs = bfs_components(n, edges)
    uf = union_find_components(n, edges)

    eigen_components = result["component_count"]

    print("\nGraph:", name)
    print("BFS Components:", bfs)
    print("Union-Find Components:", uf)
    print("Zero Eigenvalues:", eigen_components)

    assert bfs == uf == eigen_components

    print("STATUS: PASSED")

print("\nALL FIVE GRAPHS PASSED!")
