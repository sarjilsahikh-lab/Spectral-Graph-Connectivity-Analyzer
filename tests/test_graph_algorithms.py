
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ds.graph_algorithms import (
    bfs_components,
    union_find_components
)

# Graph has 2 separate connected components
node_count = 5
edges = [(0, 1), (1, 2), (3, 4)]

bfs_result = bfs_components(node_count, edges)
uf_result = union_find_components(node_count, edges)

print("BFS Components:", bfs_result)
print("Union-Find Components:", uf_result)

assert bfs_result == 2
assert uf_result == 2
assert bfs_result == uf_result

print("\nALL ALGORITHM TESTS PASSED!")
