
from db.database import (
    create_tables,
    save_graph,
    load_graph,
    save_analysis,
    load_analysis_history
)

# Create database tables
create_tables()

# Test 1: Save graph
edges = [(0, 1), (1, 2)]
save_graph(3, edges)

# Test 2: Read graph
node_count, loaded_edges = load_graph()

assert node_count == 3
assert loaded_edges == edges

# Test 3: Save analysis
result = {
    "component_count": 1,
    "eigenvalues": [0, 1, 3],
    "group_1": [0, 1],
    "group_2": [2]
}

save_analysis(result)

# Test 4: Read analysis history
history = load_analysis_history()

assert len(history) > 0
assert history[0][1] == 1

print("ALL DATABASE TESTS PASSED!")
