"""Trace a metric through typed provenance edges using recursive SQL."""
import sqlite3

TRIPLES = [
    ("weighted score", "derivedFrom", "predictions"),
    ("weighted score", "derivedFrom", "test labels"),
    ("predictions", "generatedBy", "classifier"),
    ("classifier", "trainedOn", "training split"),
    ("training split", "derivedFrom", "dataset"),
    ("test labels", "derivedFrom", "dataset"),
    ("classifier", "reviewedBy", "reviewer"),
]


def ancestors(triples, entity):
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE edge(s TEXT, p TEXT, o TEXT, PRIMARY KEY(s,p,o))")
        db.executemany("INSERT INTO edge VALUES (?,?,?)", triples)
        # UNION makes reachability finite even with accidental cycles.
        rows = db.execute("""
            WITH RECURSIVE reachable(node) AS (
                SELECT ?
                UNION
                SELECT o FROM edge JOIN reachable ON s = node
                WHERE p IN ('derivedFrom', 'generatedBy', 'trainedOn')
            )
            SELECT node FROM reachable WHERE node <> ? ORDER BY node
        """, (entity, entity))
        return [row[0] for row in rows]
    finally:
        db.close()


if __name__ == "__main__":
    print(ancestors(TRIPLES, "weighted score"))
