import numpy as np
from math_engine.jacobi_eigen import jacobi_eigen


def test_normal_case():

    L = [
        [1, -1, 0],
        [-1, 2, -1],
        [0, -1, 1]
    ]

    values, vectors = jacobi_eigen(L)

    assert np.allclose(values, [0, 1, 3])

    print("PASS: Normal case")


def test_edge_case():

    L = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
    ]

    values, vectors = jacobi_eigen(L)

    assert np.allclose(values, [0, 0, 0])

    print("PASS: Edge case")


def test_library_comparison():

    L = [
        [2, -1, -1],
        [-1, 2, -1],
        [-1, -1, 2]
    ]

    values, vectors = jacobi_eigen(L)

    numpy_values, _ = np.linalg.eigh(L)

    assert np.allclose(values, numpy_values)

    print("PASS: NumPy library comparison")


def test_orthogonality():

    L = [
        [1, -1, 0],
        [-1, 2, -1],
        [0, -1, 1]
    ]

    values, vectors = jacobi_eigen(L)

    V = np.array(vectors)

    assert np.allclose(V.T @ V, np.eye(3))

    print("PASS: Eigenvector orthogonality")


def test_eigenvector_equation():

    L = np.array([
        [1, -1, 0],
        [-1, 2, -1],
        [0, -1, 1]
    ])

    values, vectors = jacobi_eigen(L)

    V = np.array(vectors)

    assert np.allclose(
        L @ V,
        V @ np.diag(values)
    )

    print("PASS: Eigenvector equation")


if __name__ == "__main__":

    test_normal_case()
    test_edge_case()
    test_library_comparison()
    test_orthogonality()
    test_eigenvector_equation()

    print("\nALL 5 JACOBI TESTS PASSED!")