
def adjacency_matrix(node_count, edges):
    matrix = [[0 for _ in range(node_count)]
              for _ in range(node_count)]

    for u, v in edges:
        if u < 0 or v < 0 or u >= node_count or v >= node_count:
            raise ValueError("Invalid node number")

        if u == v:
            raise ValueError("Self-loops are not allowed")

        matrix[u][v] = 1
        matrix[v][u] = 1

    return matrix


def degree_matrix(adjacency):
    n = len(adjacency)
    degree = [[0 for _ in range(n)] for _ in range(n)]

    for i in range(n):
        degree[i][i] = sum(adjacency[i])

    return degree


def laplacian_matrix(degree, adjacency):
    n = len(adjacency)
    laplacian = [[0 for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(n):
            laplacian[i][j] = degree[i][j] - adjacency[i][j]

    return laplacian
