"""Đánh giá truy xuất của GraphRAG so với BM25: python -m scripts.evaluate_graphrag [--out results/graphrag_retrieval.json]

* dev  : 12 câu dùng để tìm lỗi (data/graphrag_dev_questions.json)
* test : 24 câu soạn trước khi sửa, không dùng để chỉnh hệ thống (data/graphrag_test_questions.json)
BM25 chạy trên câu hỏi đã dịch cả câu sang tiếng Anh; GraphRAG nhận câu hỏi tiếng Việt.
"""
import argparse
import json
import math
import re
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.config import DATA
from app.graphrag.engine import GraphRAG
from app.graphrag.store import LocalGraphStore

K = 4


def tokens(text):
    return [w for w in re.findall(r"\b\w\w+\b", text.lower()) if w not in ENGLISH_STOP_WORDS]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(tokens(d)) for d in docs]
        length = [sum(t.values()) for t in self.tf]
        mean = sum(length) / len(length)
        self.norm = [k1 * (1 - b + b * n / mean) for n in length]
        self.k1 = k1
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query):
        q = [w for w in tokens(query) if w in self.idf]
        return [sum(self.idf[w] * t[w] * (self.k1 + 1) / (t[w] + n) for w in q) for t, n in zip(self.tf, self.norm)]


def measure(ranked, questions):
    ranks = [next((i for i, c in enumerate(r[:K], 1) if c in q["gold"]), 0) for r, q in zip(ranked, questions)]
    out = {"n": len(ranks), "hit": sum(r > 0 for r in ranks), "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
           "missed": [q["q"] for r, q in zip(ranks, questions) if not r]}
    for group in dict.fromkeys(q.get("group") for q in questions if q.get("group")):
        rs = [r for r, q in zip(ranks, questions) if q["group"] == group]
        out[group] = f"{sum(r > 0 for r in rs)}/{len(rs)}"
    return out


def run(parts=("dev", "test")):
    store = LocalGraphStore()
    rag = GraphRAG(store=store, llm=False)
    ids = list(store._chunks)
    bm25 = BM25([store._chunks[i]["section"] + ". " + store._chunks[i]["text"] for i in ids])
    out = {"k": K, "graph": store.stats()}
    for part in parts:
        qs = json.loads((DATA / f"graphrag_{part}_questions.json").read_text(encoding="utf-8"))["questions"]
        base = []
        for q in qs:
            s = bm25.scores(q["en"])
            base.append([ids[i] for i in sorted(range(len(ids)), key=lambda i: -s[i])[:K]])
        graph = [[c["id"] for c in rag.ask(q["q"], k=K, use_llm=False)["chunks"]] for q in qs]
        out[part] = {"BM25_en": measure(base, qs), "GraphRAG_vi": measure(graph, qs)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--part", choices=["dev", "test"])
    a = ap.parse_args()
    text = json.dumps(run((a.part,) if a.part else ("dev", "test")), ensure_ascii=False, indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
