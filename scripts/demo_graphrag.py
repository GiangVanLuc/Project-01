"""BƯỚC 4: Demo kết quả + đánh giá GraphRAG so với RAG thường (chỉ truy xuất văn bản).

    python -m scripts.demo_graphrag                   # chạy bộ câu hỏi, in kết quả, ghi results/
    python -m scripts.demo_graphrag -q "Triệu chứng tiểu đường tuýp 1?"
    python -m scripts.demo_graphrag --no-llm          # không gọi Ollama (nhanh)
    python -m scripts.demo_graphrag --backend neo4j   # bắt buộc dùng Neo4j

Đánh giá (tự động, trên bộ câu hỏi có đáp án tham chiếu lấy từ chính các nguồn):
  * Entity linking acc  : câu hỏi tiếng Việt nhận đúng thực thể
  * Coverage@k          : tỉ lệ khái niệm đáp án xuất hiện trong ngữ cảnh truy xuất được
  * Source hit          : nguồn chứa đáp án có nằm trong trích dẫn
  So sánh: Baseline RAG (TF-IDF trên chunk với câu hỏi gốc) vs GraphRAG (KG + mở rộng truy vấn + hybrid).
"""
import argparse
import json
import sys
import textwrap

from app.config import RESULTS
from app.graphrag.engine import GraphRAG
from app.graphrag.ontology import ENTITY_BY_ID, INTENT_EN
from app.graphrag.store import open_store

EVAL = [
    {"q": "Triệu chứng của tiểu đường tuýp 1 là gì?", "entities": ["type1"],
     "expect": ["thirst", "frequent_urination", "weight_loss", "hunger"], "source": "S2"},
    {"q": "Các dấu hiệu thường gặp của bệnh tiểu đường?", "entities": ["diabetes"],
     "expect": ["thirst", "frequent_urination", "blurred_vision", "fatigue", "slow_healing"], "source": "S2"},
    {"q": "Yếu tố nguy cơ của tiểu đường tuýp 2 là gì?", "entities": ["type2"],
     "expect": ["overweight", "family_history", "age", "inactivity", "ethnicity"], "source": "S3"},
    {"q": "Bệnh tiểu đường gây ra những biến chứng gì?", "entities": ["diabetes"],
     "expect": ["heart_disease", "kidney_disease", "stroke", "eye_disease", "amputation", "nerve_damage"], "source": "S1"},
    {"q": "Làm sao phòng ngừa tiểu đường tuýp 2?", "entities": ["type2"],
     "expect": ["physical_activity", "healthy_eating", "weight_management", "quit_smoking"], "source": "S1"},
    {"q": "Khát nhiều và tiểu nhiều là dấu hiệu của bệnh gì?", "entities": ["thirst", "frequent_urination"],
     "expect": ["diabetes"], "source": "S2"},
    {"q": "Nguyên nhân gây tiểu đường tuýp 1?", "entities": ["type1"],
     "expect": ["autoimmune", "genes", "pancreas"], "source": "S2"},
    {"q": "Tiểu đường thai kỳ có những yếu tố nguy cơ nào?", "entities": ["gestational"],
     "expect": ["overweight", "family_history"], "source": "S2"},
    {"q": "Nhiễm toan ceton DKA có triệu chứng gì?", "entities": ["dka"],
     "expect": ["fruity_breath", "nausea", "fatigue"], "source": "S2"},
    {"q": "Người bệnh tiểu đường cần theo dõi xét nghiệm gì?", "entities": ["diabetes"],
     "expect": ["a1c", "blood_glucose", "bp_check", "foot_exam", "eye_exam"], "source": "P1"},
    {"q": "Kiểm soát bệnh tiểu đường tuýp 2 bằng cách nào?", "entities": ["type2"],
     "expect": ["medicines", "physical_activity", "healthy_eating"], "source": "S1"},
    {"q": "tieu duong co bien chung o than va mat khong?", "entities": ["diabetes", "kidney_disease", "eye_disease"],
     "expect": ["kidney_disease", "eye_disease"], "source": "S1"},
]


def baseline_rag(store, question, k):
    hits = store.search_chunks(question, k)
    return store.chunks_by_id([h["id"] for h in hits])


def translated_rag(g, question, k):
    """Baseline 2: RAG có dịch từ khóa VI→EN (dùng từ điển thực thể) nhưng KHÔNG dùng quan hệ đồ thị."""
    ents = g.link_entities(question)
    q = question + " " + " ".join(ENTITY_BY_ID[e["id"]]["name"] for e in ents)
    q += " " + " ".join(INTENT_EN[i] for i in g.detect_intents(question))
    return baseline_rag(g.store, q, k)


def _cov(chunks, expect):
    ctx = set()
    for c in chunks:
        ctx |= set(c.get("mentions", []))
    return len(set(expect) & ctx) / len(expect)


def evaluate(g: GraphRAG, k=4):
    rows = []
    for item in EVAL:
        r = g.ask(item["q"], k=k, use_llm=False)
        got_ents = {e["id"] for e in r["entities"]}
        ctx = {f["dst"] for f in r["facts"]} | {f["src"] for f in r["facts"]}
        for c in g.store.chunks_by_id([c["id"] for c in r["chunks"]]):
            ctx |= set(c.get("mentions", []))
        cov_g = len(set(item["expect"]) & ctx) / len(item["expect"])
        src_g = item["source"] in {s["id"] for s in r["sources"]}
        base = baseline_rag(g.store, item["q"], k)
        ctx_b = set()
        for c in base:
            ctx_b |= set(c.get("mentions", []))
        cov_b = len(set(item["expect"]) & ctx_b) / len(item["expect"])
        src_b = item["source"] in {c["source_id"] for c in base}
        tr = translated_rag(g, item["q"], k)
        rows.append({"question": item["q"], "entity_ok": set(item["entities"]) <= got_ents,
                     "graphrag_coverage": round(cov_g, 3), "baseline_coverage": round(cov_b, 3),
                     "translated_coverage": round(_cov(tr, item["expect"]), 3),
                     "translated_source_hit": item["source"] in {c["source_id"] for c in tr},
                     "graphrag_source_hit": src_g, "baseline_source_hit": src_b, "latency_ms": r["latency_ms"]})
    n = len(rows)
    summary = {"questions": n, "k": k, "backend": g.store.backend,
               "entity_linking_acc": round(sum(r["entity_ok"] for r in rows) / n, 3),
               "graphrag_coverage": round(sum(r["graphrag_coverage"] for r in rows) / n, 3),
               "baseline_coverage": round(sum(r["baseline_coverage"] for r in rows) / n, 3),
               "translated_coverage": round(sum(r["translated_coverage"] for r in rows) / n, 3),
               "translated_source_hit": round(sum(r["translated_source_hit"] for r in rows) / n, 3),
               "graphrag_source_hit": round(sum(r["graphrag_source_hit"] for r in rows) / n, 3),
               "baseline_source_hit": round(sum(r["baseline_source_hit"] for r in rows) / n, 3),
               "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1)}
    return summary, rows


def show(r):
    print("=" * 100)
    print("❓", r["question"])
    print(f"   backend={r['backend']} | mode={r['answer_mode']} | entities={[e['id'] for e in r['entities']]} "
          f"| intents={r['intents']} | {r['latency_ms']} ms")
    print("-" * 100)
    print(r["answer"])
    print("-" * 100)
    for s in r["sources"]:
        print(f"   [{s['id']}] {s['title']}\n        {s['url']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--backend", choices=["auto", "neo4j", "local"], default=None)
    ap.add_argument("-k", type=int, default=4)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    g = GraphRAG(store=open_store(a.backend))
    st = g.stats()
    print(f"KB_diabet: {st} ")
    if getattr(g.store, "fallback_reason", None):
        print("  (Neo4j chưa sẵn sàng → dùng bản cục bộ:", g.store.fallback_reason, ")")
    if a.question:
        show(g.ask(a.question, k=a.k, use_llm=not a.no_llm))
        return
    demo_qs = [EVAL[0]["q"], EVAL[2]["q"], EVAL[3]["q"], EVAL[4]["q"], EVAL[5]["q"], "Tăng liều insulin thế nào?"]
    md = ["# Demo GraphRAG — KB_diabet", "", f"Backend: `{g.store.backend}` · LLM: `{st.get('llm')}`", ""]
    for q in demo_qs:
        r = g.ask(q, k=a.k, use_llm=not a.no_llm)
        show(r)
        md += [f"## {q}", "", f"*Thực thể:* {', '.join(e['surface'] + '→' + e['id'] for e in r['entities']) or '—'} · "
               f"*Ý định:* {', '.join(r['intents']) or 'tổng quát'} · *Sinh:* `{r['answer_mode']}` · {r['latency_ms']} ms", "",
               textwrap.indent(r["answer"], "> ").replace("\n> \n", "\n>\n"), "", "**Nguồn:**"]
        md += [f"- [{s['id']}] [{s['title']}]({s['url']})" for s in r["sources"]] + [""]
    summary, rows = evaluate(g, a.k)
    print("=" * 100)
    print("ĐÁNH GIÁ (", summary["questions"], "câu hỏi, k =", summary["k"], ")")
    print(f"  Entity linking accuracy     : {summary['entity_linking_acc']:.0%}")
    print("                                RAG thường | RAG + dịch từ khóa | GraphRAG")
    print(f"  Coverage@k                  : {summary['baseline_coverage']:>9.0%} | {summary['translated_coverage']:>18.0%} | {summary['graphrag_coverage']:.0%}")
    print(f"  Source hit                  : {summary['baseline_source_hit']:>9.0%} | {summary['translated_source_hit']:>18.0%} | {summary['graphrag_source_hit']:.0%}")
    print(f"  Độ trễ TB (không LLM)       : {summary['avg_latency_ms']} ms")
    md += ["## Đánh giá tự động", "",
           "| Chỉ số | RAG thường (TF-IDF, câu hỏi gốc) | RAG + dịch từ khóa VI→EN | GraphRAG (KG + RAG) |", "|---|---|---|---|",
           f"| Coverage@{a.k} (khái niệm đáp án có trong ngữ cảnh) | {summary['baseline_coverage']:.0%} | {summary['translated_coverage']:.0%} | {summary['graphrag_coverage']:.0%} |",
           f"| Source hit (nguồn đúng được trích) | {summary['baseline_source_hit']:.0%} | {summary['translated_source_hit']:.0%} | {summary['graphrag_source_hit']:.0%} |",
           f"| Entity linking (câu hỏi tiếng Việt) | — | — | {summary['entity_linking_acc']:.0%} |", "",
           "| Câu hỏi | Entity | Cov. RAG | Cov. RAG+dịch | Cov. GraphRAG |", "|---|---|---|---|---|"]
    md += [f"| {r['question']} | {'✓' if r['entity_ok'] else '✗'} | {r['baseline_coverage']:.0%} | {r['translated_coverage']:.0%} | {r['graphrag_coverage']:.0%} |" for r in rows]
    md += ["", "*Lưu ý:* bộ câu hỏi nhỏ (12 câu), đáp án tham chiếu lấy từ chính 4 nguồn nên chỉ minh họa xu hướng, chưa phải benchmark."]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "graphrag_eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / "graphrag_demo.md").write_text("\n".join(md), encoding="utf-8")
    print("\nĐã ghi results/graphrag_demo.md và results/graphrag_eval.json")


if __name__ == "__main__":
    main()
