
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from math_engine.graph_matrices import (
    adjacency_matrix,
    degree_matrix,
    laplacian_matrix
)

from math_engine.spectral_analysis import spectral_analysis
from math_engine.null_space import laplacian_null_space

from ds.graph_algorithms import (
    bfs_components,
    union_find_components
)

from db.database import (
    create_tables,
    save_graph,
    save_analysis,
    load_graph,
    load_analysis_history
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Spectra | Graph Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

create_tables()


# ==========================================
# PREMIUM DARK THEME
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #090d18;
    color: #e8edff;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #101629;
    border-right: 1px solid #283653;
}

[data-testid="stSidebar"] * {
    color: #e8edff;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(120deg, #171e3b, #211c49, #102a3d);
    border: 1px solid #343b65;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero-tag {
    color: #a99aff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #b6c3df;
    font-size: 15px;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(145deg, #151e34, #10182a);
    border: 1px solid #283653;
    padding: 22px;
    border-radius: 16px;
    min-height: 125px;
}

.metric-label {
    color: #9baac7;
    font-size: 13px;
}

.metric-value {
    color: #ffffff;
    font-size: 32px;
    font-weight: 800;
    margin-top: 10px;
}

/* PANELS */

.panel {
    background: #111a2c;
    border: 1px solid #283653;
    border-radius: 16px;
    padding: 22px;
    margin: 12px 0;
}

/* ALL INPUT FIELDS */

div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea,
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: #151e34 !important;
    color: #ffffff !important;
    border: 1px solid #344563 !important;
    border-radius: 10px !important;
    caret-color: white !important;
}

/* TEXT AREA */

textarea {
    background-color: #151e34 !important;
    color: #ffffff !important;
}

/* INPUT PLACEHOLDER */

input::placeholder,
textarea::placeholder {
    color: #8292b2 !important;
    opacity: 1 !important;
}

/* INPUT LABELS */

.stTextInput label,
.stTextArea label,
.stNumberInput label {
    color: #b6c3df !important;
}

/* INPUT FOCUS */

div[data-baseweb="input"] input:focus,
div[data-baseweb="textarea"] textarea:focus {
    border: 1px solid #8b78ff !important;
    box-shadow: 0 0 8px rgba(139, 120, 255, 0.25) !important;
}

/* BUTTONS */

div.stButton > button {
    background: linear-gradient(100deg, #7557ef, #4c8df5);
    color: white !important;
    border: 0;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #a99aff;
    color: white !important;
}

/* HEADINGS */

h1, h2, h3 {
    color: #f1f4ff !important;
}

/* STREAMLIT METRICS */

[data-testid="stMetric"] {
    background: #151e34;
    border: 1px solid #283653;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #9baac7 !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid #283653;
    border-radius: 12px;
}

/* TABS */

button[data-baseweb="tab"] {
    color: #b6c3df !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #a99aff !important;
}

/* DIVIDERS AND FOOTER */

hr {
    border-color: #283653;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if st.session_state.analysis is not None and "checks" not in st.session_state.analysis:
    st.session_state.analysis = None

if "graph_data" not in st.session_state:
    st.session_state.graph_data = None


# ==========================================
# GRAPH ANALYSIS
# ==========================================

def analyze_graph(n, edges, save_to_database=True):

    edges = sorted({tuple(sorted(edge)) for edge in edges})
    A = adjacency_matrix(n, edges)
    D = degree_matrix(A)
    L = laplacian_matrix(D, A)

    result = spectral_analysis(L)

    bfs = bfs_components(n, edges)
    uf = union_find_components(n, edges)
    basis = laplacian_null_space(n, edges)
    M = np.asarray(L, dtype=float)
    V = np.asarray(result["eigenvectors"], dtype=float)
    B = np.asarray(basis, dtype=float).T
    values = np.asarray(result["eigenvalues"])
    rank = int(np.count_nonzero(np.abs(values) >= 1e-8))
    checks = {
        "Laplacian symmetry": np.allclose(M, M.T, atol=1e-8),
        "Eigenvector orthogonality": np.allclose(V.T @ V, np.eye(n), atol=1e-8),
        "Eigenvector equation": np.allclose(M @ V, V * values, atol=1e-8),
        "Null space equation": np.allclose(M @ B, 0, atol=1e-8),
        "Rank-nullity theorem": rank + len(basis) == n,
        "Component counts agree": bfs == uf == len(basis) == result["component_count"]
    }

    if save_to_database:
        save_graph(n, edges)
        save_analysis(result)

    st.session_state.analysis = {
        "basis": basis,
        "rank": rank,
        "checks": checks,
        "A": A,
        "D": D,
        "L": L,
        "result": result,
        "bfs": bfs,
        "uf": uf,
        "n": n,
        "edges": edges
    }

    st.session_state.graph_data = (n, edges)


# ==========================================
# GRAPH VISUALIZATION
# ==========================================

def graph_visualization(n, edges, result):

    fig, ax = plt.subplots(figsize=(9, 5))

    angles = np.linspace(
        0,
        2 * np.pi,
        n,
        endpoint=False
    )

    positions = {
        i: (np.cos(angles[i]), np.sin(angles[i]))
        for i in range(n)
    }

    group_1 = set(result["group_1"])

    for u, v in edges:

        x1, y1 = positions[u]
        x2, y2 = positions[v]

        ax.plot(
            [x1, x2],
            [y1, y2],
            color="#63718e",
            linewidth=2,
            zorder=1
        )

    for i in range(n):

        x, y = positions[i]

        color = "#a78bfa" if i in group_1 else "#22d3ee"

        ax.scatter(
            x,
            y,
            s=min(850, 5000 / n),
            color=color,
            edgecolors="white",
            linewidth=1.5,
            zorder=2
        )

        ax.text(
            x,
            y,
            str(i),
            color="#09111f",
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=12 if n <= 20 else (7 if n <= 60 else 3)
        )

    ax.set_facecolor("#111a2c")
    fig.patch.set_facecolor("#111a2c")
    ax.axis("off")

    return fig


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## ◈ SPECTRA")
    st.caption("GRAPH INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Graph Builder",
            "Spectral Analysis",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("**PROJECT STATUS**")
    st.success("Analysis engine connected")
    st.caption("Linear Algebra Project · Project 14")


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">GRAPH INTELLIGENCE / OVERVIEW</div>
        <h1>Understand your network.</h1>
        <p>Explore graph connectivity through linear algebra,
        eigenvalues and spectral analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.analysis is None:

        st.info(
            "No analysis available yet. "
            "Open Graph Builder to analyze your first graph."
        )

    else:

        data = st.session_state.analysis
        result = data["result"]

        c1, c2, c3, c4 = st.columns(4)

        metrics = [
            ("TOTAL NODES", data["n"]),
            ("TOTAL EDGES", len(data["edges"])),
            ("COMPONENTS", result["component_count"]),
            (
                "ALGEBRAIC CONNECTIVITY",
                f"{result['second_smallest_eigenvalue']:.4f}"
            )
        ]

        for col, (label, value) in zip(
            [c1, c2, c3, c4],
            metrics
        ):

            with col:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### Network Overview")

        left, right = st.columns([1.5, 1])

        with left:

            st.markdown(
                '<div class="panel">',
                unsafe_allow_html=True
            )

            st.markdown("**SPECTRAL NETWORK MAP**")

            fig = graph_visualization(
                data["n"],
                data["edges"],
                result
            )

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("</div>", unsafe_allow_html=True)

        with right:

            st.markdown(
                '<div class="panel">',
                unsafe_allow_html=True
            )

            st.markdown("**CONNECTIVITY VALIDATION**")

            st.metric("BFS Components", data["bfs"])
            st.metric("Union-Find Components", data["uf"])

            st.metric(
                "Zero Eigenvalue Count",
                result["component_count"]
            )

            if data["bfs"] == data["uf"] == result["component_count"]:
                st.success("All three methods agree.")
            else:
                st.error("Validation mismatch.")

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Eigenvalue Spectrum")
        st.write(result["eigenvalues"])

    # DATABASE HISTORY

    st.divider()
    st.markdown("### Database Analysis History")

    history = load_analysis_history()

    if history:

        history_data = []

        for row in history:

            history_data.append({
                "Analysis ID": row[0],
                "Components": row[1],
                "Eigenvalues": row[2],
                "Group 1": row[3],
                "Group 2": row[4]
            })

        st.dataframe(
            history_data,
            use_container_width=True
        )

    else:

        st.info("No previous analysis found in database.")


# ==========================================
# GRAPH BUILDER PAGE
# ==========================================

elif page == "Graph Builder":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">WORKSPACE / GRAPH BUILDER</div>
        <h1>Build your network.</h1>
        <p>Create a graph and run its mathematical analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):

        st.markdown("### Graph Configuration")

        n = st.number_input(
            "Number of nodes",
            min_value=2,
            max_value=300,
            value=6,
            step=1
        )

        edge_text = st.text_area(
            "Connections",
            value="0-1, 1-2, 2-0, 3-4, 4-5, 5-3, 2-3",
            height=100,
            help="Format: 0-1, 1-2, 2-3"
        )

        st.caption(
            "Node numbering starts from 0. "
            "For example, 0-1 connects node 0 and node 1."
        )

        if st.button("RUN GRAPH ANALYSIS"):

            try:

                edges = []

                if edge_text.strip():

                    for item in edge_text.split(","):

                        parts = item.strip().split("-")

                        if len(parts) != 2:
                            raise ValueError("Invalid edge format.")

                        u, v = int(parts[0]), int(parts[1])

                        if not (0 <= u < int(n) and 0 <= v < int(n)):
                            raise ValueError(
                                f"Node numbers must be between 0 and {int(n) - 1}."
                            )

                        if u == v:
                            raise ValueError("Self-loops are not allowed.")

                        edges.append((u, v))

                analyze_graph(int(n), edges)

                st.success(
                    "Analysis completed and saved to database."
                )

            except Exception as error:

                st.error(str(error))

    # LOAD SAVED GRAPH

    st.markdown("### Load Saved Graph")

    if st.button("LOAD FROM DATABASE"):

        try:

            saved_nodes, saved_edges = load_graph()

            if saved_nodes > 0:

                analyze_graph(
                    saved_nodes,
                    saved_edges,
                    save_to_database=False
                )

                st.success("Saved graph loaded successfully!")
                # Keep the success message visible.

            else:

                st.warning("No saved graph found.")

        except Exception as error:

            st.error(str(error))

    # LATEST NETWORK

    if st.session_state.analysis is not None:

        st.markdown("### Latest Network")

        data = st.session_state.analysis

        fig = graph_visualization(
            data["n"],
            data["edges"],
            data["result"]
        )

        st.pyplot(fig)
        plt.close(fig)


# ==========================================
# SPECTRAL ANALYSIS PAGE
# ==========================================

elif page == "Spectral Analysis":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">MATHEMATICAL ENGINE / ANALYSIS</div>
        <h1>Spectral intelligence.</h1>
        <p>Inspect matrices, eigenvalues and the Fiedler vector.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.analysis is None:

        st.warning("Build and analyze a graph first.")

    else:

        data = st.session_state.analysis
        result = data["result"]

        st.markdown("### Matrix Explorer")

        tab1, tab2, tab3 = st.tabs([
            "ADJACENCY MATRIX",
            "DEGREE MATRIX",
            "LAPLACIAN MATRIX"
        ])

        with tab1:
            st.dataframe(data["A"], use_container_width=True)

        with tab2:
            st.dataframe(data["D"], use_container_width=True)

        with tab3:
            st.dataframe(data["L"], use_container_width=True)

        st.markdown("### Eigenvalue Analysis")
        st.caption("Calculation method: " + result["method"])
        st.caption("Jacobi rotations for up to 10 nodes; NumPy eigh for larger graphs.")

        st.metric(
            "Connected Components",
            result["component_count"]
        )

        st.metric(
            "Second-smallest Eigenvalue",
            f"{result['second_smallest_eigenvalue']:.6f}"
        )

        st.markdown("**Eigenvalues**")
        st.write(result["eigenvalues"])

        st.markdown("**Fiedler Vector**")
        st.write(result["fiedler_vector"])

        left, right = st.columns(2)

        with left:
            st.info(f"Group 1: {result['group_1']}")

        with right:
            st.info(f"Group 2: {result['group_2']}")

        st.markdown("### Complete Eigenvector Matrix")
        st.caption("Each column corresponds to the eigenvalue at the same index.")
        st.dataframe(np.asarray(result["eigenvectors"]).round(8), use_container_width=True)

        st.markdown("### Null Space and Rank")
        c1, c2 = st.columns(2)
        c1.metric("Rank", data["rank"])
        c2.metric("Nullity", len(data["basis"]))
        st.caption("Each row is a basis vector: ones on one connected component, zeros elsewhere.")
        st.dataframe(data["basis"], use_container_width=True)
        st.latex(r"L v = 0")
        st.latex(r"\operatorname{rank}(L)+\operatorname{nullity}(L)=n")
        st.markdown("### Mathematical Validation")
        for label, passed in data["checks"].items():
            if passed:
                st.success(label + ": PASS")
            else:
                st.error(label + ": FAIL")
        if result["component_count"] > 1:
            st.info("For disconnected graphs the second eigenvalue is zero and the partition may not be unique.")

        st.markdown("### Mathematical Interpretation")

        st.write(
            "The Laplacian matrix is calculated using L = D - A. "
            "The number of zero eigenvalues equals the number "
            "of connected components. The eigenvector associated "
            "with the second-smallest eigenvalue is the Fiedler vector."
        )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">PROJECT INFORMATION</div>
        <h1>About Spectra.</h1>
        <p>A spectral graph connectivity analysis system.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Objectives")

    st.write("""
    - Represent graphs using adjacency matrices.
    - Calculate degree and Laplacian matrices.
    - Find eigenvalues and eigenvectors.
    - Determine connected components.
    - Divide a graph using the Fiedler vector.
    - Validate connectivity using BFS and Union-Find.
    - Store and retrieve graph information using SQLite.
    """)

    st.markdown("### Technology Stack")

    st.write("""
    **Language:** Python

    **Interface:** Streamlit

    **Mathematics:** NumPy

    **Visualization:** Matplotlib

    **Database:** SQLite

    **Algorithms:** BFS and Union-Find
    """)

    st.markdown("### Core Mathematical Formula")

    st.latex(r"L = D - A")

    st.latex(
        r"\text{Number of connected components}"
        r" = \text{Number of zero eigenvalues}"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "SPECTRA · GRAPH INTELLIGENCE PLATFORM · "
    "LINEAR ALGEBRA PROJECT"
)
