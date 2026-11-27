
import sqlite3

DB_NAME = "graph_analyzer.db"


def create_tables():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS nodes (
            node_id INTEGER PRIMARY KEY
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS edges (
            edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source INTEGER,
            target INTEGER
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analysis_results (
            result_id INTEGER PRIMARY KEY AUTOINCREMENT,
            component_count INTEGER,
            eigenvalues TEXT,
            group_1 TEXT,
            group_2 TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_graph(node_count, edges):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM nodes")
    cursor.execute("DELETE FROM edges")

    for node in range(node_count):
        cursor.execute(
            "INSERT INTO nodes (node_id) VALUES (?)",
            (node,)
        )

    for u, v in edges:
        cursor.execute(
            "INSERT INTO edges (source, target) VALUES (?, ?)",
            (u, v)
        )

    conn.commit()
    conn.close()


def save_analysis(result):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO analysis_results
        (component_count, eigenvalues, group_1, group_2)
        VALUES (?, ?, ?, ?)
    """, (
        result["component_count"],
        str(result["eigenvalues"]),
        str(result["group_1"]),
        str(result["group_2"])
    ))

    conn.commit()
    conn.close()


def load_graph():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT node_id FROM nodes ORDER BY node_id"
    )
    nodes = cursor.fetchall()

    cursor.execute(
        "SELECT source, target FROM edges ORDER BY edge_id"
    )
    edges = cursor.fetchall()

    conn.close()

    return len(nodes), edges


def load_analysis_history():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT result_id, component_count,
               eigenvalues, group_1, group_2
        FROM analysis_results
        ORDER BY result_id DESC
    """)

    history = cursor.fetchall()
    conn.close()

    return history
