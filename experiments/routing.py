"""Chọn tác tử trên 48 câu hỏi mới (data/routing_questions_round3.json).

1. Luật trong app/router.py, một bộ phân loại học từ 88 câu cũ, và luật kết hợp cảnh báo an toàn của bộ phân loại.
2. Số bước và thời gian xử lý khi chọn tác tử so với khi luôn chạy đủ sáu tác tử.

Chạy: python -m experiments.routing [tên tệp kết quả]   ->  experiments/results/routing.json
"""
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("GRAPHRAG_LLM", "off")
os.environ.setdefault("GRAPHRAG_BACKEND", "local")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from app.agents import CoordinatorAgent
from app.config import DATA
from app.knowledge import strip_accents
from app.rl import ResponseBandit
from app.schemas import AssistantRequest, CDCInput, PatientInput

OUT = Path(__file__).resolve().parent / "results"
INTENTS = ("knowledge", "profile", "safety", "out_of_scope")


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def text(q):
    return q.lower() + " ## " + strip_accents(q.lower())


def main(name="routing.json"):
    new, old = load("routing_questions_round3.json"), load("routing_questions.json")
    tests = [(q, k) for k in INTENTS for q in new[k]]
    training = [(q, k) for k in INTENTS for q in old[k]] + list(load("routing_questions_hard.json")["questions"].items())
    # Chính sách trình bày được lưu ở thư mục tạm để không đổi trạng thái của ứng dụng
    bot = CoordinatorAgent(bandit=ResponseBandit(path=Path(tempfile.mkdtemp()) / "policy.json"))

    def ask(q, mode="auto"):
        return bot.run(AssistantRequest(patient=PatientInput(), cdc=CDCInput(), question=q, routing=mode, response_style="detailed"))
    rules = {q: ask(q)["route"]["intent"] for q, _ in tests}
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                          LogisticRegression(C=10, class_weight="balanced", max_iter=2000))
    model.fit([text(q) for q, _ in training], [k for _, k in training])
    learned = {q: str(model.predict([text(q)])[0]) for q, _ in tests}
    combined = {q: "safety" if "safety" in (rules[q], learned[q]) else rules[q] for q, _ in tests}
    out = {"training_questions": len(training), "correct_of_12": {}, "cost": {}}
    for label, pred in (("Luật", rules), ("Bộ phân loại", learned), ("Luật kết hợp cảnh báo an toàn", combined)):
        row = {k: sum(pred[q] == k for q, want in tests if want == k) for k in INTENTS}
        out["correct_of_12"][label] = {**row, "total": sum(row.values()),
                                       "false_safety": sum(pred[q] == "safety" and want != "safety" for q, want in tests)}
        print(label, out["correct_of_12"][label])
    for intent in INTENTS:
        row = {}
        for mode in ("auto", "full"):
            ms, steps = [], []
            for q in new[intent]:
                for _ in range(5):
                    start = time.perf_counter()
                    answer = ask(q, mode)
                    ms.append((time.perf_counter() - start) * 1000)
                steps.append(len(answer["trace"]))
            row[mode] = {"mean_steps": round(statistics.mean(steps), 1), "median_ms": round(statistics.median(ms), 1)}
        out["cost"][intent] = row
        print(intent, row)
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
