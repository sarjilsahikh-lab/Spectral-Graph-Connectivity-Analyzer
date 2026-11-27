import numpy as np

from math_engine.graph_matrices import (
    adjacency_matrix,
    degree_matrix,
    laplacian_matrix
)

from math_engine.null_space import laplacian_null_space
from math_engine.spectral_analysis import spectral_analysis

from ds.graph_algorithms import (
    bfs_components,
    union_find_components
)


def validate_graph(name, n, edges, expected_components):

    A = adjacency_matrix(n, edges)
    D = degree_matrix(A)
    L = laplacian_matrix(D, A)

    A_np = np.array(A)
    D_np = np.array(D)
    L_np = np.array(L)

    # Independent adjacency reference
    reference_A = np.zeros((n, n), dtype=int)

    for u, v in edges:
        reference_A[u, v] = 1
        reference_A[v, u] = 1

    assert np.array_equal(A_np, reference_A)

    # Degree matrix validation
    reference_D = np.diag(reference_A.sum(axis=1))

    assert np.array_equal(D_np, reference_D)

    # Laplacian validation
    reference_L = reference_D - reference_A

    assert np.array_equal(L_np, reference_L)

    # Symmetry and row sums
    assert np.allclose(L_np, L_np.T)
    assert np.allclose(L_np.sum(axis=1), 0)

    # Independent library eigenvalues
    reference_values = np.linalg.eigvalsh(reference_L)

    reference_components = int(
        np.sum(np.abs(reference_values) < 1e-8)
    )

    result = spectral_analysis(L)

    assert np.allclose(
        result["eigenvalues"],
        reference_values,
        atol=1e-8
    )

    # Connectivity validation
    assert bfs_components(n, edges) == expected_components

    assert union_find_components(
        n, edges
    ) == expected_components

    assert reference_components == expected_components

    assert result["component_count"] == expected_components

    # Null space validation
    basis = laplacian_null_space(n, edges)

    B = np.array(basis, dtype=float).T

    assert len(basis) == expected_components
    assert np.allclose(L_np @ B, 0)

    assert np.linalg.matrix_rank(B) == expected_components

    rank = np.linalg.matrix_rank(L_np)

    assert rank + len(basis) == n

    # Eigenvector validation
    V = np.array(result["eigenvectors"])

    assert np.allclose(V.T @ V, np.eye(n))

    assert np.allclose(
        L_np @ V,
        V @ np.diag(result["eigenvalues"]),
        atol=1e-8
    )

    # Partition validation
    group_1 = set(result["group_1"])
    group_2 = set(result["group_2"])

    assert not group_1.intersection(group_2)
    assert group_1.union(group_2) == set(range(n))

    if n >= 2:
        assert group_1 and group_2

    print(
        f"PASS: {name} | "
        f"Components: {expected_components} | "
        f"Rank: {rank} | "
        f"Nullity: {len(basis)}"
    )


def test_invalid_edges():

    invalid_cases = [
        [(0, 3)],
        [(-1, 1)],
        [(1, 1)]
    ]

    for edges in invalid_cases:

        try:
            adjacency_matrix(3, edges)

        except ValueError:
            continue

        raise AssertionError("Invalid edge was accepted")

    print("PASS: Invalid edge handling")


if __name__ == "__main__":

    validate_graph(
        "Chain Graph",
        4,
        [(0, 1), (1, 2), (2, 3)],
        1
    )

    validate_graph(
        "Triangle Graph",
        3,
        [(0, 1), (1, 2), (2, 0)],
        1
    )

    validate_graph(
        "Disconnected Graph",
        4,
        [(0, 1), (2, 3)],
        2
    )

    validate_graph(
        "Edgeless Graph",
        4,
        [],
        4
    )

    validate_graph(
        "Star Graph",
        5,
        [(0, 1), (0, 2), (0, 3), (0, 4)],
        1
    )

    validate_graph(
        "Single Node",
        1,
        [],
        1
    )

    validate_graph(
        "Large Graph",
        300,
        [(i, i + 1) for i in range(299)],
        1
    )

    test_invalid_edges()

    print("\nALL 8 VALIDATION CASES PASSED!")
