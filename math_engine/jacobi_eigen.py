import math


def jacobi_eigen(matrix, tolerance=1e-10, max_iterations=10000):
    n = len(matrix)

    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("Matrix must be non-empty and square")

    A = [[float(value) for value in row] for row in matrix]

    for i in range(n):
        for j in range(n):
            if abs(A[i][j] - A[j][i]) > tolerance:
                raise ValueError("Matrix must be symmetric")

    # Identity matrix for eigenvectors
    V = [
        [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]

    for iteration in range(max_iterations):

        # Find largest off-diagonal element
        p, q = 0, 0
        max_value = 0.0

        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > max_value:
                    max_value = abs(A[i][j])
                    p, q = i, j

        # Stop when matrix becomes diagonal
        if max_value < tolerance:
            break

        angle = 0.5 * math.atan2(
            2 * A[p][q],
            A[q][q] - A[p][p]
        )

        c = math.cos(angle)
        s = math.sin(angle)

        app = A[p][p]
        aqq = A[q][q]
        apq = A[p][q]

        A[p][p] = c*c*app - 2*s*c*apq + s*s*aqq
        A[q][q] = s*s*app + 2*s*c*apq + c*c*aqq

        A[p][q] = 0.0
        A[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                akp = A[k][p]
                akq = A[k][q]

                A[k][p] = c*akp - s*akq
                A[p][k] = A[k][p]

                A[k][q] = s*akp + c*akq
                A[q][k] = A[k][q]

        # Update eigenvectors
        for k in range(n):
            vkp = V[k][p]
            vkq = V[k][q]

            V[k][p] = c*vkp - s*vkq
            V[k][q] = s*vkp + c*vkq

    else:
        raise RuntimeError("Jacobi algorithm did not converge")

    eigenvalues = [A[i][i] for i in range(n)]

    # Sort eigenvalues and corresponding eigenvectors
    order = sorted(range(n), key=lambda i: eigenvalues[i])

    eigenvalues = [eigenvalues[i] for i in order]

    eigenvectors = [
        [V[row][i] for i in order]
        for row in range(n)
    ]

    return eigenvalues, eigenvectors


if __name__ == "__main__":

    L = [
        [1, -1, 0],
        [-1, 2, -1],
        [0, -1, 1]
    ]

    values, vectors = jacobi_eigen(L)

    print("Eigenvalues:")
    print([round(v, 6) for v in values])

    print("\nEigenvectors:")
    for row in vectors:
        print([round(v, 6) for v in row])