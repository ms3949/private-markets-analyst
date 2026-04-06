"""
rag_search.py
=============
RAG retrieval layer for the Private Markets News Intelligence Analyst.

Data source: SQLite database (knowledge_base.db) populated with facts and
statistics extracted from McKinsey's Global Private Markets Report 2025
("Braced for Shifting Weather"), covering 2024 private markets data.

Search method: SQL LIKE keyword search across title and content columns,
returning the top N matches as a JSON-serializable list of dicts.
"""

import sqlite3
import json
import os

# ── Path config ───────────────────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.db")


def search_knowledge_base(query: str, top_n: int = 3) -> list[dict]:
    """
    Search the McKinsey knowledge base using keyword matching.

    Splits the query into individual words and builds a SQL query that matches
    any document whose title OR content contains at least one keyword.
    Results are ranked by the number of matching keywords (most matches first).

    Parameters
    ----------
    query : str
        Natural language query (e.g. "PE fundraising 2024 decline")
    top_n : int
        Maximum number of results to return (default: 3)

    Returns
    -------
    list[dict]
        List of {"id", "title", "content", "category"} dicts,
        ordered by relevance (most keyword hits first).
    """
    keywords = [w.strip() for w in query.lower().split() if len(w.strip()) > 2]
    if not keywords:
        return []

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Build a relevance score: count how many keywords match per row
    score_cases = " + ".join(
        f"(CASE WHEN LOWER(title) LIKE '%{kw}%' OR LOWER(content) LIKE '%{kw}%' THEN 1 ELSE 0 END)"
        for kw in keywords
    )
    where_clauses = " OR ".join(
        f"(LOWER(title) LIKE '%{kw}%' OR LOWER(content) LIKE '%{kw}%')"
        for kw in keywords
    )

    sql = f"""
        SELECT id, title, content, category,
               ({score_cases}) AS relevance_score
        FROM documents
        WHERE {where_clauses}
        ORDER BY relevance_score DESC
        LIMIT {top_n}
    """

    rows = cur.execute(sql).fetchall()
    conn.close()

    return [
        {
            "id": row["id"],
            "title": row["title"],
            "content": row["content"],
            "category": row["category"],
        }
        for row in rows
    ]


def format_context(results: list[dict]) -> str:
    """
    Formats search results into a clean context string for injection into prompts.

    Parameters
    ----------
    results : list[dict]
        Output of search_knowledge_base()

    Returns
    -------
    str
        Formatted context block with source titles and content.
    """
    if not results:
        return "No relevant context found in the McKinsey knowledge base."

    lines = ["[McKinsey Global Private Markets Report 2025 — Verified Facts]\n"]
    for i, doc in enumerate(results, 1):
        lines.append(f"[{i}] {doc['title']} (Category: {doc['category']})")
        lines.append(doc["content"])
        lines.append("")

    return "\n".join(lines)


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "PE fundraising decline 2024",
        "buyout entry multiples dry powder",
        "secondaries LP-led transaction volume",
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        print("="*60)
        results = search_knowledge_base(q)
        print(format_context(results))
