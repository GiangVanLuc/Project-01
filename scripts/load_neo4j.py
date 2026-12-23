"""Nạp file db_diabet.cypher vào Neo4j (tương đương `cypher-shell -f db_diabet.cypher`).

    $env:NEO4J_URI='bolt://localhost:7687'; $env:NEO4J_USER='neo4j'; $env:NEO4J_PASSWORD='diabetes123'
    python -m scripts.load_neo4j                       # nạp data/kb/db_diabet.cypher
    python -m scripts.load_neo4j --file C:\\db_diabet\\db_diabet.cypher
"""
import argparse
import os
import time

from app.config import DATA


def split_statements(text: str):
    buf = []
    for line in text.splitlines():
        if line.strip().startswith("//") or not line.strip():
            continue
        buf.append(line)
        if line.rstrip().endswith(";"):
            yield "\n".join(buf).rstrip().rstrip(";")
            buf = []
    if buf:
        yield "\n".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(DATA / "kb" / "db_diabet.cypher"))
    ap.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    ap.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    ap.add_argument("--password", default=os.getenv("NEO4J_PASSWORD", "diabetes123"))
    ap.add_argument("--database", default=os.getenv("NEO4J_DATABASE") or None)
    a = ap.parse_args()
    from neo4j import GraphDatabase
    stmts = list(split_statements(open(a.file, encoding="utf-8").read()))
    print(f"Nạp {len(stmts)} câu lệnh Cypher từ {a.file} → {a.uri}")
    t0 = time.time()
    with GraphDatabase.driver(a.uri, auth=(a.user, a.password), notifications_min_severity="OFF") as drv, drv.session(database=a.database) as s:
        for i, st in enumerate(stmts, 1):
            s.run(st).consume()
            if i % 200 == 0:
                print(f"  {i}/{len(stmts)}")
        rows = s.run("MATCH (n) WITH labels(n) AS l UNWIND l AS lab RETURN lab, count(*) AS n ORDER BY n DESC").data()
        rels = s.run("MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS n ORDER BY n DESC").data()
    print(f"Xong trong {time.time() - t0:.1f}s")
    print("Nút :", ", ".join(f"{r['lab']}={r['n']}" for r in rows))
    print("Cạnh:", ", ".join(f"{r['rel']}={r['n']}" for r in rels))
    print("Mở Neo4j Browser http://localhost:7474 và thử:\n"
          "  MATCH (d:Disease {id:'type2'})-[r]->(x) RETURN d,r,x")


if __name__ == "__main__":
    main()
