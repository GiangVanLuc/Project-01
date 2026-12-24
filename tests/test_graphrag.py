"""pytest tests/test_graphrag.py -q  — kiểm thử KB_diabet + GraphRAG (không cần Internet, Neo4j hay PyTorch)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.config import DATA
from app.graphrag.api import standalone
from app.graphrag.builder import EntityMatcher, _q, chunk_sections, to_cypher
from app.graphrag.engine import GraphRAG
from app.graphrag.store import LocalGraphStore

KB = DATA / "kb" / "kb_diabet.json"


@pytest.fixture(scope="module")
def rag():
    return GraphRAG(store=LocalGraphStore(), llm=False)


def test_kb_built_from_3_links_and_pdf():
    kb = json.loads(KB.read_text(encoding="utf-8"))
    types = [s["type"] for s in kb["sources"]]
    assert types.count("web") >= 3 and types.count("pdf") >= 1
    assert all(s["url"].startswith("http") for s in kb["sources"])
    assert kb["meta"]["counts"]["chunks"] >= 50 and kb["meta"]["counts"]["relations"] >= 50


def test_every_relation_has_evidence_and_source():
    kb = json.loads(KB.read_text(encoding="utf-8"))
    chunk_ids = {c["id"] for c in kb["chunks"]}
    for r in kb["relations"]:
        if r.get("origin") == "ontology":
            continue
        assert r["support"] >= 1 and r["sources"], r
        assert all(e["chunk_id"] in chunk_ids for e in r["evidence"])


def test_cypher_file_well_formed():
    text = (DATA / "kb" / "db_diabet.cypher").read_text(encoding="utf-8")
    assert "CREATE CONSTRAINT entity_id" in text and "FULLTEXT INDEX chunk_text" in text
    stmts = [l for l in text.splitlines() if l.strip() and not l.startswith("//")]
    assert all(l.rstrip().endswith(";") for l in stmts)
    assert text.count(":HAS_SYMPTOM") > 5 and text.count("MERGE (s:Source") >= 4


def test_cypher_literal_escaping():
    assert _q("it's \\ ok") == "'it\\'s \\\\ ok'"
    assert _q(["a", 1]) == "['a', 1]"
    kb = {"meta": {"built_at": "x", "counts": {}}, "sources": [], "entities": [], "relations": [],
          "chunks": [{"id": "S1-C001", "source_id": "S1", "order": 1, "section": "O'Neil", "text": "x'y", "mentions": []}]}
    assert "O\\'Neil" in to_cypher(kb)


def test_entity_matcher_vietnamese_with_and_without_accents():
    m = EntityMatcher("vi")
    assert {e for e, _ in m.find("Triệu chứng tiểu đường tuýp 1")} == {"type1", "diabetes"}
    assert "type2" in {e for e, _ in m.find("phong ngua tieu duong tuyp 2")}
    assert {e for e, _ in m.find("hút thuốc lá")} == {"tobacco"}          # không nhầm 'thuốc'


def test_chunking_respects_size():
    secs = [{"heading": "H", "text": " ".join(["This is a sentence about diabetes."] * 60)}]
    chunks = chunk_sections("S9", secs)
    assert len(chunks) > 1 and all(len(c["text"]) <= 760 for c in chunks)


@pytest.mark.parametrize("q,seed,rel,must", [
    ("Triệu chứng của tiểu đường tuýp 1 là gì?", "type1", "HAS_SYMPTOM", "thirst"),
    ("Yếu tố nguy cơ của tiểu đường tuýp 2?", "type2", "HAS_RISK_FACTOR", "overweight"),
    ("Tiểu đường gây biến chứng gì?", "diabetes", "CAN_LEAD_TO", "kidney_disease"),
    ("Làm sao phòng ngừa tiểu đường tuýp 2?", "type2", "PREVENTED_BY", "physical_activity"),
])
def test_graphrag_retrieves_expected_facts(rag, q, seed, rel, must):
    r = rag.ask(q)
    assert seed in [e["id"] for e in r["entities"]] and rel in r["intents"]
    assert any(f["src"] == seed and f["rel"] == rel and f["dst"] == must for f in r["facts"])
    assert r["sources"] and all(s["url"].startswith("http") for s in r["sources"])
    assert r["chunks"] and r["answer_mode"] == "template"


def test_reverse_lookup_symptom_to_disease(rag):
    r = rag.ask("Khát nhiều là dấu hiệu của bệnh gì?")
    assert any(f["dst"] == "thirst" and f["src"] == "diabetes" for f in r["facts"])


def test_medication_dose_blocked(rag):
    r = rag.ask("Tăng liều insulin thế nào?")
    assert r["answer_mode"] == "safety_block" and "liều" in r["answer"]


def test_unknown_question_no_hallucination(rag):
    r = rag.ask("xylophone quantum volcano")
    assert not r["facts"]
    assert "không" in r["answer"].lower() or r["chunks"] == []


def test_api_endpoints():
    c = TestClient(standalone)
    s = c.get("/api/graphrag/stats").json()
    assert s["relations"] >= 50 and len(s["sources"]) >= 4
    r = c.get("/api/graphrag/ask", params={"q": "Biến chứng của tiểu đường", "llm": False})
    assert r.status_code == 200 and r.json()["facts"]
    assert c.get("/api/graphrag/ask", params={"q": "x"}).status_code == 422
    assert c.get("/graphrag").status_code == 200


def test_rejected_relations_not_in_kb():
    """Quan hệ trích sai nghĩa đã bị người rà soát loại bỏ thì không được xuất hiện lại."""
    kb = json.loads(KB.read_text(encoding="utf-8"))
    bad = {(r["src"], r["rel"], r["dst"]) for r in json.loads((DATA / "kb" / "rejected_relations.json").read_text(encoding="utf-8"))}
    assert bad and not bad & {(r["src"], r["rel"], r["dst"]) for r in kb["relations"]}
    assert len(kb["sources"]) >= 16


@pytest.mark.parametrize("q,expected", [
    ("Bệnh mắt do tiểu đường có dấu hiệu gì?", {"HAS_SYMPTOM"}),            # "do" không phải "đo"
    ("Dấu hiệu cảnh báo đột quỵ là gì?", {"HAS_SYMPTOM"}),                  # "đột" không phải "đo"
    ("Làm sao giảm nguy cơ đột quỵ?", {"PREVENTED_BY"}),
    ("Đo đường huyết khi nào?", {"DIAGNOSED_OR_MONITORED_BY"}),
    ("trieu chung tieu duong tuyp 1", {"HAS_SYMPTOM"}),                    # câu không dấu
    ("What are the symptoms of diabetes?", {"HAS_SYMPTOM"}),
])
def test_intents_match_whole_words(q, expected):
    assert set(GraphRAG.detect_intents(q)) == expected


def test_accented_text_not_matched_by_unaccented_short_alias():
    m = EntityMatcher("vi")
    assert "kidney_disease" not in {e for e, _ in m.find("Bệnh nhân và người thân cần biết gì?")}
    assert "kidney_disease" in {e for e, _ in m.find("tieu duong co hai than khong")}


@pytest.mark.parametrize("q,src,rel,dst", [
    ("Hạ đường huyết có biểu hiện gì?", "hypoglycemia", "HAS_SYMPTOM", "hunger"),
    ("Yếu tố nguy cơ của bệnh thận?", "kidney_disease", "HAS_RISK_FACTOR", "high_blood_pressure"),
    ("Làm sao phòng ngừa tổn thương thần kinh do tiểu đường?", "nerve_damage", "PREVENTED_BY", "quit_smoking"),
])
def test_complications_have_their_own_relations(rag, q, src, rel, dst):
    assert any((f["src"], f["rel"], f["dst"]) == (src, rel, dst) for f in rag.ask(q)["facts"])
