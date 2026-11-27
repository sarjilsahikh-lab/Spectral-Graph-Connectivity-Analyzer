
def bfs_components(node_count, edges):
    graph = [[] for _ in range(node_count)]

    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    visited = [False] * node_count
    components = 0

    for start in range(node_count):
        if not visited[start]:
            components += 1
            queue = [start]
            visited[start] = True

            while queue:
                node = queue.pop(0)

                for neighbor in graph[node]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

    return components


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a

    def count_components(self):
        return len(set(self.find(i) for i in range(len(self.parent))))


def union_find_components(node_count, edges):
    uf = UnionFind(node_count)

    for u, v in edges:
        uf.union(u, v)

    return uf.count_components()
