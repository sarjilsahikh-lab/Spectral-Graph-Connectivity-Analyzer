
# Spectral Graph Connectivity Analyzer

## 1. Project Overview

The Spectral Graph Connectivity Analyzer is a Python-based application that studies graph connectivity using Linear Algebra.

The project represents a graph using matrices and analyzes its structure using the Graph Laplacian matrix and eigenvalues.

It also uses Breadth-First Search (BFS) and Union-Find algorithms to identify connected components.

The application provides a graphical dashboard using Streamlit.

## 2. Objectives

- Create and visualize graphs.
- Generate the Adjacency Matrix.
- Calculate the Degree Matrix.
- Calculate the Laplacian Matrix.
- Find eigenvalues and eigenvectors.
- Identify connected components.
- Divide a graph into two groups using the Fiedler vector.
- Store graph data and analysis results in an SQLite database.

## 3. Mathematical Concepts Used

### Adjacency Matrix (A)

The adjacency matrix represents the connections between nodes in a graph.

If two nodes are connected, their corresponding matrix entry is 1. Otherwise, it is 0.

### Degree Matrix (D)

The degree matrix is a diagonal matrix where each diagonal entry represents the number of connections of a node.

### Laplacian Matrix (L)

The Laplacian matrix is calculated using:

L = D - A

Where:
- L = Laplacian Matrix
- D = Degree Matrix
- A = Adjacency Matrix

### Eigenvalues

Eigenvalues of the Laplacian matrix help determine the connectivity of a graph.

The number of zero eigenvalues is equal to the number of connected components.

### Fiedler Vector

The eigenvector corresponding to the second-smallest eigenvalue is called the Fiedler vector.

It is used to divide a graph into two groups.

## 4. Technologies Used

- Python 3
- NumPy
- Matplotlib
- Streamlit
- SQLite
- Pytest

## 5. Project Structure

```text
Spectral_Graph_Analyzer/
│
├── app/
│   └── main.py
│
├── math_engine/
│   ├── graph_matrices.py
│   ├── spectral_analysis.py
│   └── null_space.py
│
├── ds/
│   └── graph_algorithms.py
│
├── db/
│   └── database.py
│
├── tests/
│   ├── test_graph_matrices.py
│   ├── test_graph_algorithms.py
│   ├── test_spectral.py
│   ├── test_null_space.py
│   └── test_five_graphs.py
│
├── report/
│
└── README.md
```

## 6. Installation

### Step 1: Install Python

Install Python 3 from the official Python website.

### Step 2: Install Required Libraries

Open the terminal in the project folder and run:

```bash
pip install numpy matplotlib streamlit pytest
```

## 7. How to Run the Project

Open the terminal in the project folder and execute:

```bash
streamlit run app/main.py
```

The application will open in the browser.

## 8. How to Use the Application

1. Open the application.
2. Go to the Graph Builder section.
3. Enter the number of nodes.
4. Add edges between nodes.
5. Generate the graph.
6. Open Spectral Analysis.
7. View the Adjacency, Degree and Laplacian matrices.
8. View eigenvalues and connected components.
9. Analyze the Fiedler vector and graph partition.
10. Save the graph and analysis results in the database.

## 9. Algorithms Used

### Breadth-First Search (BFS)

BFS is used to find connected components by visiting all reachable nodes.

Time Complexity: O(V + E)

### Union-Find

Union-Find is used to group connected nodes into components.

With path compression and union by rank, its operations have nearly constant amortized time.

### Eigenvalue Calculation

NumPy's `numpy.linalg.eigh()` function is used to calculate the eigenvalues and eigenvectors of the symmetric Laplacian matrix.

## 10. Database

The project uses SQLite for storing information.

The database contains three main tables:

- **nodes:** Stores graph node information.
- **edges:** Stores connections between nodes.
- **analysis_results:** Stores graph analysis results.

## 11. Testing and Validation

The project validates the relationship between the number of zero eigenvalues and the number of connected components.

Five graph examples are used:

1. Chain Graph
2. Triangle Graph
3. Two Separate Pairs
4. Graph with No Edges
5. Star Graph

The results are compared using BFS, Union-Find and eigenvalue analysis.

## 12. Limitations

- The application is designed primarily for undirected graphs.
- Large graphs may require more computational resources.
- Eigenvalue calculations can become expensive for very large matrices.
- Graph partitioning using the Fiedler vector is a spectral approximation and may not always produce a balanced partition.

## 13. Team Contributions

**Team Size:** 3 Members

- Member 1: ____________________
- Member 2: ____________________
- Member 3: ____________________

Add each member's actual contribution before submission.

## 14. Use of Artificial Intelligence

AI assistance was used during project development for learning, understanding mathematical concepts, debugging and improving documentation.

The team reviewed and tested the implementation and is responsible for understanding and explaining the project.

## 15. Conclusion

The Spectral Graph Connectivity Analyzer demonstrates how Linear Algebra can be applied to graph theory.

By using adjacency matrices, degree matrices, Laplacian matrices and eigenvalues, the project identifies graph connectivity and divides graphs into groups.

It combines mathematical concepts, data structures, algorithms, database management and visualization in one application.
