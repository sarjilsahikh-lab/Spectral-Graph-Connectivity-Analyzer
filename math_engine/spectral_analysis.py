import numpy as np
from math_engine.jacobi_eigen import jacobi_eigen


def spectral_analysis(laplacian):

    L = np.array(laplacian, dtype=float)
    n = len(L)

    if n == 0:
        raise ValueError("Graph must contain nodes")

    # From-scratch algorithm for small graphs
    if n <= 10:
        values, vectors = jacobi_eigen(L.tolist())

        eigenvalues = np.array(values)
        eigenvectors = np.array(vectors)

        method = "Jacobi Rotation (From Scratch)"

    # NumPy for larger graphs
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(L)

        method = "NumPy eigh"

    tolerance = 1e-8

    eigenvalues[np.abs(eigenvalues) < tolerance] = 0.0

    component_count = int(
        np.sum(np.abs(eigenvalues) < tolerance)
    )

    if n >= 2:

        second_smallest = float(eigenvalues[1])
        fiedler_vector = eigenvectors[:, 1]

        group_1 = [
            i for i in range(n)
            if fiedler_vector[i] < 0
        ]

        group_2 = [
            i for i in range(n)
            if fiedler_vector[i] >= 0
        ]

        # Ensure both groups contain nodes
        if not group_1 or not group_2:

            order = np.argsort(fiedler_vector)
            midpoint = n // 2

            group_1 = sorted(order[:midpoint].tolist())
            group_2 = sorted(order[midpoint:].tolist())

    else:

        second_smallest = None
        fiedler_vector = np.zeros(n)

        group_1 = [0]
        group_2 = []

    return {
        "eigenvalues": eigenvalues.tolist(),
        "eigenvectors": eigenvectors.tolist(),
        "component_count": component_count,
        "second_smallest_eigenvalue": second_smallest,
        "fiedler_vector": fiedler_vector.tolist(),
        "group_1": group_1,
        "group_2": group_2,
        "method": method
    }