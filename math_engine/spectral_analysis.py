
import numpy as np


def spectral_analysis(laplacian):
    L = np.array(laplacian, dtype=float)

    if L.shape[0] < 2:
        raise ValueError("Graph must have at least 2 nodes")

    # Find eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Count zero eigenvalues
    component_count = int(np.sum(np.abs(eigenvalues) < 1e-8))

    # Second-smallest eigenvalue
    second_eigenvalue = eigenvalues[1]

    # Corresponding eigenvector (Fiedler vector)
    fiedler_vector = eigenvectors[:, 1]

    # Divide nodes into two groups
    group_1 = []
    group_2 = []

    for i, value in enumerate(fiedler_vector):
        if value < 0:
            group_1.append(i)
        else:
            group_2.append(i)

    # Fallback if one group is empty
    if not group_1 or not group_2:
        median = np.median(fiedler_vector)
        group_1 = [
            i for i, value in enumerate(fiedler_vector)
            if value <= median
        ]
        group_2 = [
            i for i, value in enumerate(fiedler_vector)
            if value > median
        ]

    return {
        "eigenvalues": eigenvalues.tolist(),
        "component_count": component_count,
        "second_smallest_eigenvalue": float(second_eigenvalue),
        "fiedler_vector": fiedler_vector.tolist(),
        "group_1": group_1,
        "group_2": group_2
    }
