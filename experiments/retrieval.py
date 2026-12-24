"""Các phép đo truy xuất của tiểu luận.

  vi     : 42 câu hỏi trên 51 đoạn tiếng Việt (TF-IDF, BM25, LSA, RRF, phương pháp của project)
  dev    : 24 câu tiếng Việt trên 320 đoạn tiếng Anh của KB_diabet (12 câu ban đầu và 12 câu dùng để tìm lỗi)
  test   : 24 câu kiểm tra độc lập trên KB_diabet
  reject : nhận ra câu hỏi ngoài phạm vi bằng ngưỡng điểm, so với bộ lọc phạm vi

Chạy: python -m experiments.retrieval vi dev test reject   ->  experiments/results/retrieval_<tên>.json
"""
import collections
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from app.config import DATA
from app.graphrag.engine import GraphRAG
from app.graphrag.ontology import ENTITY_BY_ID, INTENT_EN
from app.graphrag.store import LocalGraphStore
from app.knowledge import KnowledgeEngine

OUT = Path(__file__).resolve().parent / "results"
K = 4
# Bản dịch của 12 câu trong scripts/demo_graphrag.py, theo đúng thứ tự
EVAL_EN = ["What are the symptoms of type 1 diabetes?", "What are the common signs of diabetes?",
           "What are the risk factors for type 2 diabetes?", "What complications does diabetes cause?",
           "How can type 2 diabetes be prevented?", "Being very thirsty and urinating often are signs of which disease?",
           "What causes type 1 diabetes?", "What are the risk factors for gestational diabetes?",
           "What are the symptoms of diabetic ketoacidosis (DKA)?", "Which tests should people with diabetes monitor?",
           "How is type 2 diabetes managed?", "Does diabetes cause complications in the kidneys and eyes?"]


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def tokens(text):
    return [w for w in re.findall(r"\b\w\w+\b", unicodedata.normalize("NFC", text.lower())) if w not in ENGLISH_STOP_WORDS]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [collections.Counter(tokens(d)) for d in docs]
        length = np.array([sum(d.values()) for d in self.docs])
        self.k1, self.norm = k1, k1 * (1 - b + b * length / length.mean())
        df = collections.Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def score(self, query):
        out = np.zeros(len(self.docs))
        for w in tokens(query):
            if w in self.idf:
                f = np.array([d.get(w, 0) for d in self.docs])
                out += self.idf[w] * f * (self.k1 + 1) / (f + self.norm)
        return out


class TfIdf:
    def __init__(self, docs, **options):
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, **options)
        self.matrix = self.vectorizer.fit_transform(docs)

    def score(self, query):
        return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()


class LSA(TfIdf):
    def __init__(self, docs, dims, **options):
        super().__init__(docs, **options)
        self.svd = TruncatedSVD(dims, random_state=42).fit(self.matrix)
        self.embedding = normalize(self.svd.transform(self.matrix))

    def score(self, query):
        return self.embedding @ normalize(self.svd.transform(self.vectorizer.transform([query])))[0]


def top(scores, ids, k):
    return [ids[i] for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]


def ranks(ranked, golds):
    return [next((i for i, c in enumerate(r, 1) if c in g), 0) for r, g in zip(ranked, golds)]


def mrr(rs):
    return round(sum(1 / r for r in rs if r) / len(rs), 3)


def vietnamese_models(docs):
    return {"TF-IDF theo từ": TfIdf(docs, ngram_range=(1, 2)), "TF-IDF theo ký tự": TfIdf(docs, analyzer="char_wb", ngram_range=(2, 5)),
            "BM25": BM25(docs), "LSA, 30 chiều": LSA(docs, 30, ngram_range=(1, 2))}


def vi():
    from scripts.evaluate import RETRIEVAL_SET
    engine = KnowledgeEngine()
    ids, docs = [d["id"] for d in engine.docs], [d["title"] + ". " + d["text"] for d in engine.docs]
    questions = [(q, set(g)) for q, g in RETRIEVAL_SET] + [(q, set(g)) for q, g in load("retrieval_questions.json")["questions"]]
    ranked = {name: [top(m.score(q), ids, 10) for q, _ in questions] for name, m in vietnamese_models(docs).items()}

    def fuse(a, b):
        s = collections.defaultdict(float)
        for r in (a, b):
            for i, c in enumerate(r, 1):
                s[c] += 1 / (60 + i)
        return sorted(s, key=lambda c: -s[c])
    ranked["RRF (BM25 và TF-IDF theo ký tự)"] = [fuse(a, b) for a, b in zip(ranked["BM25"], ranked["TF-IDF theo ký tự"])]
    ranked["Project"] = [[r["id"] for r in engine.retrieve(q, 10)] for q, _ in questions]
    out = {}
    for name, r in ranked.items():
        rs = ranks(r, [g for _, g in questions])
        out[name] = {"n": len(rs), "hit@1": sum(x == 1 for x in rs), "hit@3": sum(0 < x <= 3 for x in rs), "mrr": mrr(rs)}
    return out


def english_methods():
    """Trả về {tên: hàm(câu tiếng Việt, câu tiếng Anh) -> bốn đoạn đầu} và khái niệm được nhắc trong từng đoạn."""
    kb = load("kb/kb_diabet.json")
    ids = [c["id"] for c in kb["chunks"]]
    docs = [c["section"] + ". " + c["text"] for c in kb["chunks"]]
    options = {"ngram_range": (1, 2), "stop_words": "english"}
    tfidf, bm25, lsa = TfIdf(docs, **options), BM25(docs), LSA(docs, 100, **options)
    rag = GraphRAG(store=LocalGraphStore(), llm=False)

    def keywords(q):
        return " ".join([q, *(ENTITY_BY_ID[e["id"]]["name"] for e in rag.link_entities(q)), *(INTENT_EN[i] for i in rag.detect_intents(q))])
    return {"TF-IDF, tiếng Việt": lambda vi, en: top(tfidf.score(vi), ids, K),
            "TF-IDF, dịch từ khóa": lambda vi, en: top(tfidf.score(keywords(vi)), ids, K),
            "TF-IDF, dịch cả câu": lambda vi, en: top(tfidf.score(en), ids, K),
            "BM25, dịch cả câu": lambda vi, en: top(bm25.score(en), ids, K),
            "LSA 100 chiều, dịch cả câu": lambda vi, en: top(lsa.score(en), ids, K),
            "GraphRAG, tiếng Việt": lambda vi, en: [c["id"] for c in rag.ask(vi, k=K, use_llm=False)["chunks"]],
            }, {c["id"]: set(c["mentions"]) for c in kb["chunks"]}


def coverage(ranked, questions, mentions):
    """Tỷ lệ khái niệm cần có trong đáp án được nhắc đến trong bốn đoạn, trung bình trên các câu."""
    pairs = [(r, set(q["expect"])) for r, q in zip(ranked, questions) if q.get("expect")]
    return round(float(np.mean([len(e & set().union(*(mentions[c] for c in r))) / len(e) if r else 0 for r, e in pairs])), 3)


def dev():
    from scripts.demo_graphrag import EVAL
    first = [{"q": e["q"], "en": en, "expect": e["expect"]} for e, en in zip(EVAL, EVAL_EN)]
    second = load("graphrag_dev_questions.json")["questions"]
    methods, mentions = english_methods()
    out = {}
    for name, find in methods.items():
        a, b = [find(q["q"], q["en"]) for q in first], [find(q["q"], q["en"]) for q in second]
        rs = ranks(b, [q["gold"] for q in second])
        out[name] = {"coverage_first_12": coverage(a, first, mentions), "coverage_second_12": coverage(b, second, mentions),
                     "hit@4": f"{sum(r > 0 for r in rs)}/{len(rs)}", "mrr": mrr(rs)}
    return out


def test():
    questions = load("graphrag_test_questions.json")["questions"]
    out = {}
    for name, find in english_methods()[0].items():
        rs = ranks([find(q["q"], q["en"]) for q in questions], [q["gold"] for q in questions])
        part = lambda g: "{}/{}".format(sum(r > 0 for r, q in zip(rs, questions) if q["group"] == g), sum(q["group"] == g for q in questions))
        out[name] = {"complication": part("complication"), "general": part("general"), "total": f"{sum(r > 0 for r in rs)}/{len(rs)}", "mrr": mrr(rs)}
    return out


def reject():
    """Ngưỡng điểm được chọn trên phần dev của domain_questions.json và đo trên phần test."""
    engine, data = KnowledgeEngine(), load("domain_questions.json")
    models = vietnamese_models([d["title"] + ". " + d["text"] for d in engine.docs])
    out = {}
    for name in ("BM25", "TF-IDF theo từ", "TF-IDF theo ký tự"):
        s = {p: {k: [float(models[name].score(q).max()) for q in data[p][k]] for k in ("in", "out")} for p in ("dev", "test")}
        threshold = max(sorted(s["dev"]["in"] + s["dev"]["out"]),
                        key=lambda t: sum(x >= t for x in s["dev"]["in"]) + sum(x < t for x in s["dev"]["out"]))
        out[name] = {"threshold": round(threshold, 3), "accepted_in_scope": sum(x >= threshold for x in s["test"]["in"]),
                     "rejected_out_of_scope": sum(x < threshold for x in s["test"]["out"])}
    out["Bộ lọc phạm vi"] = {"accepted_in_scope": sum(engine.in_domain(q) for q in data["test"]["in"]),
                             "rejected_out_of_scope": sum(not engine.in_domain(q) for q in data["test"]["out"])}
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for part in sys.argv[1:] or ("vi", "dev", "test", "reject"):
        result = {"vi": vi, "dev": dev, "test": test, "reject": reject}[part]()
        print("==", part)
        for name, row in result.items():
            print(f"{name:34s}", row)
        (OUT / f"retrieval_{part}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
