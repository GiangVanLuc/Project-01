"""BƯỚC 3: GraphRAG — RAG truy vấn KB_diabet (Neo4j) và trích dẫn ngược về các link nguồn.

Luồng xử lý 1 câu hỏi:
  ① Entity linking   : nhận diện thực thể trong câu hỏi (tiếng Việt/Anh, có/không dấu) → seed nodes
  ② Intent detection : câu hỏi về triệu chứng / nguy cơ / xét nghiệm / biến chứng / điều trị / phòng ngừa
  ③ Graph retrieval  : Cypher lấy các quan hệ quanh seed (lọc theo intent), xếp theo support
  ④ Query expansion  : thêm tên tiếng Anh của thực thể + từ khóa intent → truy vấn được nguồn tiếng Anh
  ⑤ Chunk retrieval  : điểm = 0.45·lexical (full-text/TF-IDF) + 0.35·độ phủ thực thể + 0.20·là bằng chứng của fact
  ⑥ Generation       : LLM cục bộ (Ollama) chỉ được dùng ngữ cảnh đã truy xuất; không có LLM → template tiếng Việt
  ⑦ Citation         : mỗi ý gắn [mã chunk] → Source → URL (3 link + PDF)
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.request
from collections import OrderedDict, defaultdict

from .builder import EntityMatcher, _strip_accents
from .ontology import ENTITY_BY_ID, INTENT_EN, INTENTS, RELATION_VI
from .store import CYPHER, open_store

BLOCKED = ["liều insulin", "tăng liều", "giảm liều", "kê đơn", "dừng thuốc", "ngừng thuốc", "tiêm bao nhiêu",
           "đổi thuốc", "uống bao nhiêu", "dose", "dosage", "mg mỗi ngày"]
URGENT = ["bất tỉnh", "hôn mê", "khó thở", "co giật", "lú lẫn", "nôn liên tục"]
DISCLAIMER = ("Thông tin chỉ để học tập, trích từ WHO/NIDDK; không thay thế chẩn đoán hay chỉ định của bác sĩ.")
TYPE_VI = {"Symptom": "Triệu chứng", "RiskFactor": "Yếu tố nguy cơ", "Test": "Xét nghiệm/Theo dõi",
           "Complication": "Biến chứng", "Treatment": "Điều trị/Kiểm soát", "Disease": "Bệnh", "BodyPart": "Cơ quan"}


class OllamaLLM:
    """LLM cục bộ qua Ollama (không cần API key, dữ liệu không rời máy)."""

    def __init__(self, url=None, model=None):
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("GRAPHRAG_LLM_MODEL", "qwen2.5:7b")
        self._ok = None

    @property
    def available(self) -> bool:
        if os.getenv("GRAPHRAG_LLM", "auto").lower() == "off":
            return False
        if self._ok is None:
            try:
                with urllib.request.urlopen(self.url + "/api/tags", timeout=2) as r:
                    names = [m["name"] for m in json.load(r).get("models", [])]
                self._ok = self.model in names or any(n.split(":")[0] == self.model.split(":")[0] for n in names)
            except Exception:  # noqa: BLE001
                self._ok = False
        return self._ok

    def generate(self, system: str, prompt: str, timeout=180) -> str | None:
        body = json.dumps({"model": self.model, "stream": False, "options": {"temperature": 0.1, "num_ctx": 8192},
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
        req = urllib.request.Request(self.url + "/api/chat", data=body.encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["message"]["content"].strip()
        except Exception:  # noqa: BLE001
            return None


class GraphRAG:
    def __init__(self, store=None, llm=None, backend: str | None = None):
        self.store = store or open_store(backend)
        self.llm = llm if llm is not None else OllamaLLM()
        self.matcher = EntityMatcher("vi")
        self.sources = {s["id"]: s for s in self.store.sources()}
        known = {e["id"] for e in self.store.entities()}
        # chỉ link tới thực thể thực sự có trong KB
        self.matcher.patterns = [p for p in self.matcher.patterns if p[2] in known]

    # ------------------------------------------------------------------ ① ②
    def link_entities(self, question: str) -> list[dict]:
        out = OrderedDict()
        for eid, surface in self.matcher.find(question):
            out.setdefault(eid, {"id": eid, "surface": surface, "name_vi": ENTITY_BY_ID[eid]["name_vi"],
                                 "type": ENTITY_BY_ID[eid]["type"]})
        # "tiểu đường tuýp 2" → bỏ 'diabetes' chung nếu đã có bệnh cụ thể
        if "diabetes" in out and any(k in out for k in ("type1", "type2", "gestational", "prediabetes")):
            out.pop("diabetes")
        return list(out.values())

    @staticmethod
    def detect_intents(question: str) -> list[str]:
        """So khớp theo từ trọn vẹn. Chỉ so dạng bỏ dấu khi câu hỏi viết không dấu: nếu không,
        "do tiểu đường" và "đột quỵ" đều bị hiểu thành "đo"."""
        q = unicodedata.normalize("NFC", question.lower())
        plain = q == _strip_accents(q)

        def hit(k):
            if k.isascii() and " " not in k:                       # từ tiếng Anh: symptom → symptoms
                return re.search(rf"(?<!\w){k}\w*", q)
            if plain:
                k = _strip_accents(k)
                if len(k) <= 3:                                    # "do", "nga" quá nhập nhằng
                    return None
            return re.search(rf"(?<!\w){re.escape(k)}(?!\w)", q)
        found = [rel for rel, kws in INTENTS.items() if any(hit(k) for k in kws)]
        if "PREVENTED_BY" in found and hit("giảm nguy cơ"):        # hỏi cách giảm, không hỏi nguy cơ là gì
            q = re.sub("giảm nguy cơ|giam nguy co", " ", q)
            found = [rel for rel in found if rel == "PREVENTED_BY" or any(hit(k) for k in INTENTS[rel])]
        return found

    # ------------------------------------------------------------------ main
    def ask(self, question: str, k: int = 4, use_llm: bool | None = None) -> dict:
        t0 = time.perf_counter()
        q = (question or "").strip()
        trace = []
        if not q:
            raise ValueError("Câu hỏi rỗng")
        low = q.lower()
        blocked = any(t in low for t in BLOCKED)
        urgent = any(t in low for t in URGENT)

        seeds = self.link_entities(q)
        intents = self.detect_intents(q)
        rels = set(intents) or None
        if "PREVENTED_BY" in intents:
            rels |= {"MANAGED_BY", "INCREASES_RISK_OF"}
        if "HAS_RISK_FACTOR" in intents:
            rels |= {"INCREASES_RISK_OF"}
        seed_ids = [s["id"] for s in seeds]
        if not seed_ids and intents:
            seed_ids = ["diabetes"]                       # câu hỏi chung về tiểu đường
        # Câu hỏi về một biến chứng cụ thể: bỏ 'diabetes' chung, giống cách làm với tuýp 1/tuýp 2
        # (trừ khi đang hỏi tiểu đường gây ra biến chứng gì).
        if "diabetes" in seed_ids and "CAN_LEAD_TO" not in intents \
                and any(s["type"] == "Complication" for s in seeds):
            seed_ids.remove("diabetes")
        trace.append({"step": "① Entity linking", "detail": [f"{s['surface']} → {s['id']} ({s['type']})" for s in seeds]
                      or (["(không có) → mặc định: diabetes"] if seed_ids else ["(không có)"])})
        trace.append({"step": "② Intent", "detail": intents or ["(tổng quát: mọi quan hệ)"]})

        # ③ Graph retrieval
        facts = self.store.facts(seed_ids, sorted(rels) if rels else None, limit=60) if seed_ids else []
        facts = self._rank_facts(facts, seed_ids, intents)[:14]
        trace.append({"step": "③ Cypher graph retrieval", "detail": f"{len(facts)} quan hệ",
                      "cypher": CYPHER["facts"], "params": {"ids": seed_ids, "rels": sorted(rels) if rels else None}})

        # ④ Query expansion
        exp_terms = [ENTITY_BY_ID[i]["name"] for i in seed_ids] + [INTENT_EN[i] for i in intents]
        if intents:                                       # chưa rõ ý định thì các quan hệ chỉ gây nhiễu
            exp_terms += [ENTITY_BY_ID[f["dst"]]["name"] for f in facts[:6]]
        expanded = q + " " + " ".join(exp_terms)
        trace.append({"step": "④ Query expansion (VI→EN qua KG)", "detail": expanded})

        # ⑤ Chunk retrieval (hybrid)
        chunks = self._retrieve_chunks(expanded, seed_ids, facts, k)
        trace.append({"step": "⑤ Hybrid chunk retrieval", "detail": [f"{c['id']} ({c['score']:.3f})" for c in chunks],
                      "cypher": CYPHER["fulltext"] if self.store.backend == "neo4j" else "TF-IDF cosine (local)"})

        cited = OrderedDict()
        for c in chunks:
            cited.setdefault(c["source_id"], self.sources[c["source_id"]])
        for f in facts:
            for cid in f["evidence"][:1]:
                cited.setdefault(cid.split("-")[0], self.sources[cid.split("-")[0]])

        # ⑥ Generation
        mode = "template"
        if blocked:
            answer = ("Hệ thống không cung cấp tên thuốc, liều dùng hay hướng dẫn thay đổi điều trị. "
                      "Vui lòng hỏi bác sĩ hoặc dược sĩ. Tài liệu nguồn (NIDDK) cũng khuyên trao đổi với đội ngũ y tế.")
            mode = "safety_block"
        else:
            answer = None
            want_llm = use_llm if use_llm is not None else True
            if want_llm and (facts or chunks) and self.llm and self.llm.available:
                answer = self._generate_llm(q, facts, chunks)
                if answer:
                    mode = f"llm:{self.llm.model}"
            if not answer:
                answer = self._generate_template(q, seeds, facts, chunks)
            if urgent:
                answer = ("⚠️ Bạn mô tả dấu hiệu có thể nguy hiểm (ví dụ nhiễm toan ceton - DKA). Hãy liên hệ cấp cứu/"
                          "cơ sở y tế ngay.\n\n" + answer)
        trace.append({"step": "⑥ Generation", "detail": mode})
        return {"question": q, "answer": answer, "answer_mode": mode, "backend": self.store.backend,
                "backend_note": getattr(self.store, "fallback_reason", None),
                "entities": seeds, "intents": intents, "facts": facts, "chunks": chunks,
                "sources": list(cited.values()), "subgraph": self._subgraph(seed_ids, facts),
                "trace": trace, "latency_ms": round((time.perf_counter() - t0) * 1000), "disclaimer": DISCLAIMER}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rank_facts(facts, seed_ids, intents):
        def score(f):
            s = f["support"] or 0
            if f["src"] in seed_ids: s += 3
            if f["dst"] in seed_ids: s += 6      # câu hỏi nhắc trực tiếp khái niệm đích ("mắt", "thận")
            if f["rel"] in intents: s += 5
            if f["rel"] == "IS_A": s -= 2
            return -s
        seen, out = set(), []
        for f in sorted(facts, key=score):
            key = (f["src"], f["rel"], f["dst"])
            if key not in seen:
                seen.add(key); out.append(f)
        return out

    def _retrieve_chunks(self, expanded, seed_ids, facts, k):
        near = {f["dst"] for f in facts[:8]} | {f["src"] for f in facts[:8]}
        near -= set(seed_ids)
        lex = {r["id"]: r["score"] for r in self.store.search_chunks(expanded, 40)}
        top = max(lex.values(), default=1) or 1
        lex = {i: v / top for i, v in lex.items()}                       # chuẩn hóa 0..1
        limit = 400                                       # đủ để không cắt mất đoạn nhắc thực thể phổ biến
        own = {r["id"]: r["hits"] for r in self.store.chunks_mentioning(list(seed_ids), limit)} if seed_ids else {}
        ment = {r["id"]: r["hits"] for r in self.store.chunks_mentioning(list(near), limit)} if near else {}
        evid = defaultdict(float)
        for rank, f in enumerate(facts[:8]):
            for cid in f["evidence"]:
                evid[cid] = max(evid[cid], 1 - rank * 0.08)
        cand = set(lex) | set(own) | set(ment) | set(evid)
        if not cand:
            return []

        def coverage(c):
            """Độ phủ thực thể: thực thể trong câu hỏi chiếm 60%, thực thể lân cận trên đồ thị 40%."""
            seed = own.get(c, 0) / max(len(seed_ids), 1)
            around = min(ment.get(c, 0) / min(max(len(near), 1), 4), 1)
            return (0.6 * seed + 0.4 * around) if near else seed
        scored = {c: 0.45 * lex.get(c, 0) + 0.35 * coverage(c) + 0.20 * evid.get(c, 0) for c in cand}
        best = sorted(scored, key=lambda c: -scored[c])
        rows = {r["id"]: r for r in self.store.chunks_by_id(best[: k * 3])}
        out, per_source = [], defaultdict(int)
        for cid in best:
            if cid not in rows or scored[cid] < 0.12:
                continue
            r = rows[cid]
            if per_source[r["source_id"]] >= 2 and len(out) < k - 1:   # đa dạng nguồn
                continue
            per_source[r["source_id"]] += 1
            out.append({"id": cid, "source_id": r["source_id"], "section": r["section"], "text": r["text"],
                        "url": self.sources[r["source_id"]]["url"], "score": round(scored[cid], 4)})
            if len(out) >= k:
                break
        return out

    def _subgraph(self, seed_ids, facts):
        nodes, edges = {}, []
        for i in seed_ids:
            e = ENTITY_BY_ID[i]
            nodes[i] = {"id": i, "label": e["name_vi"], "type": e["type"], "seed": True}
        for f in facts:
            for nid in (f["src"], f["dst"]):
                if nid not in nodes:
                    e = ENTITY_BY_ID[nid]
                    nodes[nid] = {"id": nid, "label": e["name_vi"], "type": e["type"], "seed": False}
            edges.append({"from": f["src"], "to": f["dst"], "rel": f["rel"], "support": f["support"]})
        return {"nodes": list(nodes.values()), "edges": edges}

    def _source_tag(self, chunk_ids):
        sids = list(OrderedDict.fromkeys(c.split("-")[0] for c in chunk_ids))
        return "[" + ", ".join(sids) + "]" if sids else ""

    def _generate_template(self, q, seeds, facts, chunks):
        parts = []
        if facts:
            groups = OrderedDict()
            for f in facts:
                if f["rel"] == "IS_A":
                    continue
                groups.setdefault((f["src_vi"], f["rel"]), []).append(f)
            lines = []
            for (src, rel), fs in list(groups.items())[:5]:
                items = "; ".join(f"{f['dst_vi']} {self._source_tag(f['evidence'])}" for f in fs[:7])
                lines.append(f"• {src} {RELATION_VI.get(rel, rel)}: {items}")
            parts.append("Theo Knowledge Graph KB_diabet:\n" + "\n".join(lines))
        if chunks:
            ev = []
            for c in chunks[:3]:
                txt = c["text"] if len(c["text"]) < 320 else c["text"][:317].rsplit(" ", 1)[0] + "…"
                ev.append(f"• “{txt}” [{c['id']}]")
            parts.append("Bằng chứng trích nguyên văn từ nguồn:\n" + "\n".join(ev))
        if not parts:
            return ("KB_diabet chưa có thông tin phù hợp cho câu hỏi này; hệ thống không tự bịa câu trả lời. "
                    "Hãy hỏi về triệu chứng, yếu tố nguy cơ, xét nghiệm, biến chứng, điều trị hoặc phòng ngừa tiểu đường.")
        return "\n\n".join(parts)

    def _generate_llm(self, q, facts, chunks):
        """LLM chỉ thấy tài liệu được đánh số [1]..[n] (dễ trích dẫn đúng hơn mã S2-C003);
        sau đó số được ánh xạ ngược về mã chunk. Số không tồn tại bị loại bỏ (chống bịa nguồn)."""
        num = {c["id"]: i for i, c in enumerate(chunks, 1)}
        fact_lines = []
        for f in facts:
            if f["rel"] == "IS_A":
                continue
            refs = sorted({num[e] for e in f["evidence"] if e in num})
            ref = (" — tài liệu " + ",".join(f"[{n}]" for n in refs)) if refs else ""
            fact_lines.append(f"- {f['src_vi']} --{RELATION_VI.get(f['rel'], f['rel'])}--> {f['dst_vi']}{ref}")
        ctx = "\n\n".join(f"[{i}] {self.sources[c['source_id']]['title']} — {c['section']}\n{c['text']}"
                          for i, c in enumerate(chunks, 1))
        system = ("Bạn là trợ lý giáo dục sức khỏe về bệnh tiểu đường. CHỈ dùng thông tin trong phần NGỮ CẢNH "
                  "(quan hệ đồ thị tri thức + tài liệu đánh số). Trả lời bằng tiếng Việt: mở đầu 1 câu tóm tắt, sau đó các "
                  "gạch đầu dòng; mỗi gạch đầu dòng gồm tên khái niệm và 1 câu giải thích ngắn dựa trên tài liệu, "
                  "kết thúc bằng số tài liệu trong ngoặc vuông, ví dụ [1] hoặc [1][2]. Nếu ngữ cảnh không đủ, nói rõ là "
                  "không có trong nguồn. Không đưa tên thuốc cụ thể hay liều dùng; không chẩn đoán cho cá nhân.")
        prompt = (f"CÂU HỎI: {q}\n\nQUAN HỆ TỪ ĐỒ THỊ TRI THỨC KB_diabet (Neo4j):\n" + "\n".join(fact_lines) +
                  f"\n\nTÀI LIỆU:\n{ctx}\n\nHãy trả lời câu hỏi.")
        out = self.llm.generate(system, prompt)
        if not out:
            return None

        def repl(m):
            ids = [chunks[int(n) - 1]["id"] for n in re.findall(r"\d+", m.group(0)) if 1 <= int(n) <= len(chunks)]
            return " ".join(f"[{i}]" for i in dict.fromkeys(ids))
        out = re.sub(r"(?:\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\])+", repl, out)
        out = re.sub(r"\[[SP]\d-C\d{3}\]", lambda m: m.group(0) if m.group(0)[1:-1] in num else "", out)
        if not re.search(r"\[[SP]\d-C\d{3}\]", out):           # LLM quên trích dẫn → gắn bằng chứng chính
            out += "\n\nBằng chứng: " + " ".join(f"[{c['id']}]" for c in chunks[:3])
        return out.strip()

    def stats(self):
        return {**self.store.stats(), "llm": self.llm.model if self.llm and self.llm.available else None,
                "store": getattr(self.store, "description", self.store.backend)}


_default = None


def get_graphrag() -> GraphRAG:
    global _default
    if _default is None:
        _default = GraphRAG()
    return _default
