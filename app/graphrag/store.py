"""Hai backend lưu trữ cho KB_diabet, cùng một giao diện:

* Neo4jGraphStore : truy vấn Neo4j thật bằng Cypher (sau khi nạp db_diabet.cypher)
* LocalGraphStore : đọc kb_diabet.json vào NetworkX — dùng khi máy chưa bật Neo4j,
                    chạy đúng logic tương đương các câu Cypher bên dưới.

`open_store()` tự chọn: thử Neo4j trước (NEO4J_URI/NEO4J_USER/NEO4J_PASSWORD), lỗi thì dùng Local.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..config import DATA

KB_JSON = DATA / "kb" / "kb_diabet.json"

# Các câu Cypher GraphRAG dùng (hiển thị trong demo để giải thích cách RAG truy vấn KB)
CYPHER = {
    "entities": "MATCH (e:Entity) RETURN e.id AS id, labels(e) AS labels, e.name AS name, "
                "e.name_vi AS name_vi, e.aliases_en AS aliases_en, e.aliases_vi AS aliases_vi",
    "facts": "MATCH (a:Entity)-[r]->(b:Entity)\n"
             "WHERE (a.id IN $ids OR b.id IN $ids) AND ($rels IS NULL OR type(r) IN $rels)\n"
             "RETURN a.id AS src, a.name_vi AS src_vi, type(r) AS rel, b.id AS dst, b.name_vi AS dst_vi,\n"
             "       [l IN labels(b) WHERE l <> 'Entity'][0] AS dst_type, r.support AS support,\n"
             "       r.evidence AS evidence, r.sources AS sources, r.quote AS quote\n"
             "ORDER BY r.support DESC LIMIT $limit",
    "chunks_by_id": "MATCH (c:Chunk)-[:FROM_SOURCE]->(s:Source) WHERE c.id IN $ids\n"
                    "OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)\n"
                    "RETURN c.id AS id, c.text AS text, c.section AS section, s.id AS source_id, collect(e.id) AS mentions",
    "chunks_mentioning": "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE e.id IN $ids\n"
                         "RETURN c.id AS id, count(e) AS hits ORDER BY hits DESC LIMIT $limit",
    "fulltext": "CALL db.index.fulltext.queryNodes('chunk_text', $q) YIELD node, score\n"
                "RETURN node.id AS id, score LIMIT $limit",
    "sources": "MATCH (s:Source) OPTIONAL MATCH (s)<-[:FROM_SOURCE]-(c:Chunk)\n"
               "RETURN s.id AS id, s.type AS type, s.url AS url, s.title AS title, s.publisher AS publisher, count(c) AS chunk_count",
    "stats": "CALL () { MATCH (n:Entity) RETURN count(n) AS entities } CALL () { MATCH (c:Chunk) RETURN count(c) AS chunks }\n"
             "CALL () { MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS relations } CALL () { MATCH (s:Source) RETURN count(s) AS sources }\n"
             "RETURN entities, chunks, relations, sources",
}


class LocalGraphStore:
    backend = "local"
    description = "NetworkX (nạp từ data/kb/kb_diabet.json) — mô phỏng đúng các truy vấn Cypher"

    def __init__(self, path: Path = KB_JSON):
        if not path.exists():
            raise FileNotFoundError(f"Chưa có {path}. Chạy: python -m scripts.build_kb")
        kb = json.loads(path.read_text(encoding="utf-8"))
        self.meta = kb["meta"]
        self._sources = {s["id"]: s for s in kb["sources"]}
        self._chunks = {c["id"]: c for c in kb["chunks"]}
        self._entities = {e["id"]: e for e in kb["entities"]}
        self.g = nx.MultiDiGraph()
        for e in kb["entities"]:
            self.g.add_node(e["id"], **e)
        for r in kb["relations"]:
            self.g.add_edge(r["src"], r["dst"], key=r["rel"], **r)
        ids = list(self._chunks)
        self._chunk_ids = ids
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._mat = self._vec.fit_transform([self._chunks[i]["section"] + ". " + self._chunks[i]["text"] for i in ids])

    # ---- truy vấn
    def entities(self):
        return [dict(e, labels=["Entity", e["type"]]) for e in self._entities.values()]

    def facts(self, ids, rels=None, limit=40):
        ids = set(ids)
        out = []
        for a, b, k, d in self.g.edges(keys=True, data=True):
            if (a in ids or b in ids) and (rels is None or k in rels):
                out.append({"src": a, "src_vi": self._entities[a]["name_vi"], "rel": k, "dst": b,
                            "dst_vi": self._entities[b]["name_vi"], "dst_type": self._entities[b]["type"],
                            "support": d.get("support", 0), "evidence": [e["chunk_id"] for e in d.get("evidence", [])],
                            "sources": d.get("sources", []),
                            "quote": d["evidence"][0]["sentence"] if d.get("evidence") else ""})
        out.sort(key=lambda f: -f["support"])
        return out[:limit]

    def chunks_by_id(self, ids):
        return [dict(self._chunks[i]) for i in ids if i in self._chunks]

    def chunks_mentioning(self, ids, limit=30):
        ids = set(ids)
        hits = [(c["id"], len(ids.intersection(c["mentions"]))) for c in self._chunks.values()]
        hits = [h for h in hits if h[1] > 0]
        hits.sort(key=lambda h: -h[1])
        return [{"id": i, "hits": n} for i, n in hits[:limit]]

    def search_chunks(self, text, limit=30):
        sims = cosine_similarity(self._vec.transform([text]), self._mat)[0]
        order = sims.argsort()[::-1][:limit]
        return [{"id": self._chunk_ids[i], "score": float(sims[i])} for i in order if sims[i] > 0]

    def sources(self):
        return list(self._sources.values())

    def stats(self):
        c = self.meta["counts"]
        return {"backend": self.backend, "built_at": self.meta["built_at"], **c}


class Neo4jGraphStore:
    backend = "neo4j"

    def __init__(self, uri=None, user=None, password=None, database=None):
        from neo4j import GraphDatabase
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.db = database or os.getenv("NEO4J_DATABASE") or None
        self.driver = GraphDatabase.driver(self.uri, notifications_min_severity="OFF", auth=(user or os.getenv("NEO4J_USER", "neo4j"),
                                                           password or os.getenv("NEO4J_PASSWORD", "diabetes123")),
                                           connection_timeout=3)
        self.driver.verify_connectivity()
        if self._run(CYPHER["stats"])[0]["chunks"] == 0:
            raise RuntimeError("Neo4j đang chạy nhưng chưa nạp KB_diabet (chạy python -m scripts.load_neo4j)")
        self.description = f"Neo4j {self.uri}"
        self._ents = None

    def _run(self, cypher, **params):
        with self.driver.session(database=self.db) as s:
            return [r.data() for r in s.run(cypher, params)]

    def entities(self):
        if self._ents is None:
            rows = self._run(CYPHER["entities"])
            self._ents = [{"id": r["id"], "type": [l for l in r["labels"] if l != "Entity"][0], "name": r["name"],
                           "name_vi": r["name_vi"], "aliases_en": r["aliases_en"], "aliases_vi": r["aliases_vi"],
                           "labels": r["labels"]} for r in rows]
        return self._ents

    def facts(self, ids, rels=None, limit=40):
        return self._run(CYPHER["facts"], ids=list(ids), rels=list(rels) if rels else None, limit=limit)

    def chunks_by_id(self, ids):
        rows = {r["id"]: r for r in self._run(CYPHER["chunks_by_id"], ids=list(ids))}
        return [rows[i] for i in ids if i in rows]

    def chunks_mentioning(self, ids, limit=30):
        return self._run(CYPHER["chunks_mentioning"], ids=list(ids), limit=limit)

    def search_chunks(self, text, limit=30):
        import re
        terms = [t for t in re.findall(r"[A-Za-z0-9]{3,}", text)][:40]
        if not terms:
            return []
        rows = self._run(CYPHER["fulltext"], q=" OR ".join(terms), limit=limit)
        top = max((r["score"] for r in rows), default=1) or 1
        return [{"id": r["id"], "score": r["score"] / top * 0.6} for r in rows]

    def sources(self):
        return self._run(CYPHER["sources"])

    def stats(self):
        r = self._run(CYPHER["stats"])[0]
        return {"backend": self.backend, "uri": self.uri, **r}

    def close(self):
        self.driver.close()


def open_store(prefer: str | None = None):
    """prefer: 'neo4j' | 'local' | None (tự động: thử Neo4j trước)."""
    prefer = (prefer or os.getenv("GRAPHRAG_BACKEND", "auto")).lower()
    if prefer in ("auto", "neo4j"):
        try:
            return Neo4jGraphStore()
        except Exception as exc:  # noqa: BLE001 — Neo4j chưa chạy / chưa cài driver
            if prefer == "neo4j":
                raise
            store = LocalGraphStore()
            store.fallback_reason = f"{exc.__class__.__name__}: {str(exc)[:160]}"
            return store
    return LocalGraphStore()
