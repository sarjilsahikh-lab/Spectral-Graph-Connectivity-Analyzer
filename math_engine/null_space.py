
def laplacian_null_space(node_count, edges):

    graph = [[] for _ in range(node_count)]

    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    visited = [False] * node_count
    basis = []

    for start in range(node_count):

        if not visited[start]:

            vector = [0] * node_count
            queue = [start]
            visited[start] = True
            vector[start] = 1

            while queue:

                node = queue.pop(0)

                for neighbor in graph[node]:

                    if not visited[neighbor]:
                        visited[neighbor] = True
                        vector[neighbor] = 1
                        queue.append(neighbor)

            basis.append(vector)

    return basis
