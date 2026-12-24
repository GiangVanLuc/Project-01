"""Xây Knowledge Base (Knowledge Graph) từ nguồn thật: 3 trang web + 1 file PDF.

Pipeline:
  1. fetch     : tải trang web / PDF (có cache trong data/kb/raw để chạy lại offline)
  2. parse     : HTML → các mục theo heading h2/h3; PDF → theo trang
  3. chunk     : tách câu, gộp thành đoạn ≤ ~700 ký tự (Chunk)
  4. NER       : nhận diện thực thể bằng từ điển ontology (longest-match, word boundary)
  5. RE        : trích quan hệ ở mức CÂU: Disease –[REL]→ Entity, REL suy ra từ loại thực thể,
                 mỗi quan hệ lưu bằng chứng (chunk id, câu gốc, URL nguồn) và độ hỗ trợ (support)
  6. export    : kb_diabet.json (dùng cho chế độ offline) + db_diabet.cypher (nạp vào Neo4j)
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .ontology import (ENTITIES, ENTITY_BY_ID, HEADING_RELATIONS, PREVENTION_TRIGGERS, RELATION_BY_TYPE,
                       RISK_TRIGGERS)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")
MAX_CHUNK_CHARS = 700


# --------------------------------------------------------------------------- fetch
def fetch(source: dict, raw_dir: Path, refresh: bool = False) -> Path:
    """Tải nguồn về data/kb/raw (giữ cache). Nguồn PDF có thể là file cục bộ (`path`)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if source.get("path"):
        p = Path(source["path"])
        if not p.is_absolute():
            p = raw_dir.parent.parent.parent / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    ext = ".pdf" if source["type"] == "pdf" else ".html"
    target = raw_dir / f"{source['id']}{ext}"
    if target.exists() and target.stat().st_size > 1000 and not refresh:
        return target
    import requests
    r = requests.get(source["url"], headers={"User-Agent": UA, "Accept-Language": "en-US,en"}, timeout=60)
    r.raise_for_status()
    if source["type"] == "pdf" and not r.content.startswith(b"%PDF"):
        raise ValueError(f"{source['url']} không trả về PDF")
    target.write_bytes(r.content)
    return target


# --------------------------------------------------------------------------- parse
def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\ufffd", " ").replace("•", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_html(path: Path) -> tuple[str, list[dict]]:
    """Trả về (title, sections). Mỗi section = {heading, text}. Danh sách <li> được gộp
    vào câu dẫn trước đó ("Symptoms include: a; b; c.") để giữ ngữ cảnh khi trích quan hệ."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    title = _clean(soup.title.get_text()) if soup.title else path.stem
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "button"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body
    sections, heading, parts = [], title, []

    def flush():
        txt = _clean(" ".join(parts))
        if len(txt) > 40:
            sections.append({"heading": heading, "text": txt})

    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if el.find_parent("li") is not None and el.name == "p":
            continue
        txt = _clean(el.get_text(" "))
        if not txt:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            flush(); parts = []; heading = txt
        elif el.name == "li":
            if el.find("li"):
                continue
            # nối mục danh sách vào câu dẫn: "...include: a; b; c"
            if txt.endswith(".") and len(txt) > 60 and txt[0].isupper():
                # mục danh sách là câu hoàn chỉnh (vd. "Key facts" của WHO) → giữ như câu riêng
                if parts and parts[-1].endswith(";"):
                    parts[-1] = parts[-1][:-1] + "."
                parts.append(txt)
            else:
                parts.append(txt.rstrip(".") + ";")
        else:
            if parts and parts[-1].endswith(";"):
                parts[-1] = parts[-1][:-1] + "."
            parts.append(txt if txt.endswith((".", ":", "?", "!")) else txt + ".")
    flush()
    # bỏ các mục điều hướng / thử nghiệm lâm sàng không phải nội dung y khoa
    skip = ("clinical trial", "clinical studies", "home; health information", "on this page", "references", "related", "this content is provided", "in this section")
    sections = [s for s in sections if not any(k in s["heading"].lower() for k in skip)]
    sections = [s for s in sections if not s["text"].lower().startswith(skip)]
    return title, sections


def parse_pdf(path: Path) -> tuple[str, list[dict]]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else path.stem)
    sections = []
    for i, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        txt = re.sub(r"-\n(\w)", r"\1", txt)          # nối từ bị gạch nối xuống dòng
        txt = re.sub(r"\n\s*[\u2022\ufffd\u25cf\-]\s*", "; ", txt)  # bullet → ;
        txt = _clean(txt)
        if len(txt) > 60:
            sections.append({"heading": f"Page {i}", "text": txt})
    return _clean(str(title)), sections


# --------------------------------------------------------------------------- chunk
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) > 15]


def chunk_sections(source_id: str, sections: list[dict]) -> list[dict]:
    chunks = []
    for sec in sections:
        buf: list[str] = []
        for sent in split_sentences(sec["text"]) or [sec["text"]]:
            if buf and len(" ".join(buf)) + len(sent) > MAX_CHUNK_CHARS:
                chunks.append((sec["heading"], buf)); buf = []
            buf.append(sent)
        if buf:
            chunks.append((sec["heading"], buf))
    out = []
    for i, (heading, sents) in enumerate(chunks, 1):
        out.append({"id": f"{source_id}-C{i:03d}", "source_id": source_id, "order": i,
                    "section": heading, "text": " ".join(sents), "sentences": sents})
    return out


# --------------------------------------------------------------------------- NER
def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D")


class EntityMatcher:
    """Nhận diện thực thể bằng từ điển, ưu tiên alias dài nhất, không chồng lấn."""

    def __init__(self, lang: str = "en"):
        pairs = []
        for e in ENTITIES:
            aliases = e["en"] if lang == "en" else e["vi"] + e["en"]
            for a in aliases:
                pairs.append((a.lower(), e["id"]))
        pairs.sort(key=lambda p: -len(p[0]))
        self.patterns = [(re.compile(r"(?<![\w])" + re.escape(a) + r"(?![\w])", re.I), a, eid) for a, eid in pairs]
        self.lang = lang

    def find(self, text: str) -> list[tuple[str, str]]:
        """Trả về [(entity_id, chuỗi khớp)] theo thứ tự xuất hiện."""
        taken: list[tuple[int, int]] = []
        hits = []
        variants = [text] if self.lang == "en" else [text, _strip_accents(text)]
        for pat, alias, eid in self.patterns:
            for variant in variants:
                for m in pat.finditer(variant):
                    s, t = m.span()
                    if any(s < b and t > a for a, b in taken):
                        continue
                    taken.append((s, t)); hits.append((s, eid, m.group(0)))
            if self.lang != "en":
                # alias không dấu khớp trên câu đã bỏ dấu
                # Câu có dấu thì không so alias một âm tiết đã bỏ dấu: "thân" không phải "thận".
                plain = _strip_accents(alias)
                if plain != alias and (" " in plain or text == _strip_accents(text)):
                    for m in re.finditer(r"(?<![\w])" + re.escape(plain) + r"(?![\w])", _strip_accents(text), re.I):
                        s, t = m.span()
                        if any(s < b and t > a for a, b in taken):
                            continue
                        taken.append((s, t)); hits.append((s, eid, m.group(0)))
        hits.sort()
        return [(eid, txt) for _, eid, txt in hits]


# --------------------------------------------------------------------------- RE
SPECIFIC_DISEASES = ["type1", "type2", "gestational", "prediabetes"]
SUBJECTS = SPECIFIC_DISEASES + ["dka"]   # DKA cũng có triệu chứng riêng


def _section_disease(heading: str) -> str | None:
    h = heading.lower()
    if "type 1" in h: return "type1"
    if "type 2" in h: return "type2"
    if "gestational" in h or "pregnan" in h: return "gestational"
    if "prediabetes" in h: return "prediabetes"
    return None


def extract_relations(chunks: list[dict], sources: dict, matcher: EntityMatcher):
    """Trích quan hệ ở mức câu. Chủ thể = bệnh cụ thể nhắc trong câu; nếu không có thì bệnh
    theo heading của mục; nếu không có nữa thì 'diabetes' (mọi nguồn đều nói về tiểu đường)."""
    rels: dict[tuple, dict] = {}
    mentions: dict[str, set] = defaultdict(set)

    def add(src, rel, dst, chunk, sentence):
        if src == dst:
            return
        key = (src, rel, dst)
        r = rels.setdefault(key, {"src": src, "rel": rel, "dst": dst, "evidence": [], "sources": set()})
        if chunk["id"] not in [e["chunk_id"] for e in r["evidence"]]:
            r["evidence"].append({"chunk_id": chunk["id"], "sentence": sentence[:400]})
        r["sources"].add(sources[chunk["source_id"]]["url"])

    for ch in chunks:
        sec_dz = _section_disease(ch["section"])
        for sent in ch["sentences"]:
            # Câu có danh sách: "Lead-in include: a; b; c" → chủ thể lấy từ câu dẫn (segment đầu),
            # từng mục a/b/c gắn với chủ thể đó. Tránh gán nhầm bệnh nhắc ở mục khác.
            segments = [g for g in sent.split(";") if g.strip()]
            lead_ids = [eid for eid, _ in matcher.find(segments[0])]
            dz = list(dict.fromkeys(i for i in lead_ids if i in SUBJECTS))
            subjects = dz or ([sec_dz] if sec_dz else ["diabetes"])
            low = sent.lower()
            prevent = any(t in low for t in PREVENTION_TRIGGERS)
            risky = any(t in low for t in RISK_TRIGGERS)
            all_ids = []
            for seg in segments:
                ids = list(dict.fromkeys(eid for eid, _ in matcher.find(seg)))
                all_ids += ids
                for eid in ids:
                    mentions[ch["id"]].add(eid)
                    ent = ENTITY_BY_ID[eid]
                    if ent["type"] == "Disease":
                        # "type 2 ... more likely if they: have prediabetes; history of gestational diabetes"
                        if (seg is not segments[0] and risky and eid in ("prediabetes", "gestational")
                                and "type2" in subjects):
                            add(eid, "INCREASES_RISK_OF", "type2", ch, sent)
                        continue
                    rel = RELATION_BY_TYPE[ent["type"]]
                    if ent["type"] == "Treatment" and prevent:
                        rel = "PREVENTED_BY"
                    for s in subjects:
                        add(s, rel, eid, ch, sent)
            # bệnh → bệnh: tiền tiểu đường / tiểu đường thai kỳ làm tăng nguy cơ tuýp 2
            if "type2" in all_ids and risky and len(segments) <= 2:
                for other in ("prediabetes", "gestational"):
                    if other in all_ids:
                        add(other, "INCREASES_RISK_OF", "type2", ch, sent)
        if sec_dz:
            mentions[ch["id"]].add(sec_dz)
    out = []
    for r in rels.values():
        r["sources"] = sorted(r["sources"])
        r["support"] = len(r["evidence"])
        r["evidence"] = r["evidence"][:5]
        out.append(r)
    # phân cấp bệnh (ontology, không cần bằng chứng văn bản)
    for sub in ("type1", "type2", "gestational"):
        out.append({"src": sub, "rel": "IS_A", "dst": "diabetes", "evidence": [], "sources": [], "support": 0,
                    "origin": "ontology"})
    out.sort(key=lambda r: (r["src"], r["rel"], -r["support"], r["dst"]))
    return out, {k: sorted(v) for k, v in mentions.items()}


def extract_complication_relations(chunks: list[dict], sources: dict, matcher: EntityMatcher) -> list[dict]:
    """Quan hệ có chủ thể là biến chứng, lấy từ trang chuyên đề (vd. "Diabetic Kidney Disease").

    Tên trang cho biết chủ thể, tiêu đề mục cho biết loại quan hệ; chỉ nhận thực thể đúng loại của
    quan hệ đó. Mục không rõ loại thì bỏ qua để tránh gán sai.
    """
    rels: dict[tuple, dict] = {}
    topic = {}
    for sid, s in sources.items():
        ids = [e for e, _ in matcher.find(s["title"]) if ENTITY_BY_ID[e]["type"] == "Complication"]
        topic[sid] = list(dict.fromkeys(ids))
    for ch in chunks:
        heading = ch["section"].lower()
        rule = next((r for r in HEADING_RELATIONS if any(t in heading for t in r[2])), None)
        if not rule or not topic[ch["source_id"]]:
            continue
        rel, types, _ = rule
        # Trang có hai chủ đề (tim, đột quỵ): câu hoặc tiêu đề nhắc riêng chủ đề nào thì chỉ gán cho chủ đề đó.
        def about(text, subjects):
            named = {e for e, _ in matcher.find(text)}
            return [s for s in subjects if s in named] or subjects
        in_section = about(ch["section"], topic[ch["source_id"]])
        for sent in ch["sentences"]:
            found = dict.fromkeys(e for e, _ in matcher.find(sent) if ENTITY_BY_ID[e]["type"] in types)
            for src in about(sent, in_section):
                for dst in found:
                    if src == dst:
                        continue
                    r = rels.setdefault((src, rel, dst), {"src": src, "rel": rel, "dst": dst, "evidence": [], "sources": set()})
                    if ch["id"] not in [e["chunk_id"] for e in r["evidence"]]:
                        r["evidence"].append({"chunk_id": ch["id"], "sentence": sent[:400]})
                    r["sources"].add(sources[ch["source_id"]]["url"])
    return [{**r, "sources": sorted(r["sources"]), "support": len(r["evidence"]), "evidence": r["evidence"][:5]}
            for r in rels.values()]


# --------------------------------------------------------------------------- build
def build_kb(sources_cfg: list[dict], raw_dir: Path, refresh: bool = False, log=print, rejected=()) -> dict:
    matcher = EntityMatcher("en")
    sources, chunks = {}, []
    for src in sources_cfg:
        path = fetch(src, raw_dir, refresh)
        title, sections = parse_pdf(path) if src["type"] == "pdf" else parse_html(path)
        cks = chunk_sections(src["id"], sections)
        sources[src["id"]] = {"id": src["id"], "type": src["type"], "url": src["url"],
                              "title": src.get("title") or title, "publisher": src.get("publisher", ""),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                              "chunk_count": len(cks)}
        chunks.extend(cks)
        log(f"  [{src['id']}] {src['type']:4s} {len(sections):3d} mục → {len(cks):3d} chunk  {src['url']}")
    relations, mentions = extract_relations(chunks, sources, matcher)
    relations += extract_complication_relations(chunks, sources, matcher)
    relations.sort(key=lambda r: (r["src"], r["rel"], -r["support"], r["dst"]))
    # Quan hệ trích tự động nhưng người rà soát thấy sai nghĩa (data/kb/rejected_relations.json)
    bad = {(r["src"], r["rel"], r["dst"]) for r in rejected}
    relations = [r for r in relations if (r["src"], r["rel"], r["dst"]) not in bad]
    used = {r["src"] for r in relations} | {r["dst"] for r in relations} | {e for v in mentions.values() for e in v}
    entities = [{k: e[k] for k in ("id", "type", "name", "name_vi")} | {"aliases_en": e["en"], "aliases_vi": e["vi"]}
                for e in ENTITIES if e["id"] in used]
    for ch in chunks:
        ch["mentions"] = mentions.get(ch["id"], [])
        ch.pop("sentences", None)
    return {"meta": {"name": "KB_diabet", "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                     "extraction": "dictionary NER (ontology EN/VI) + sentence-level relation extraction with evidence",
                     "counts": {"sources": len(sources), "chunks": len(chunks), "entities": len(entities),
                                "relations": len(relations)}},
            "sources": list(sources.values()), "chunks": chunks, "entities": entities, "relations": relations}


# --------------------------------------------------------------------------- Cypher export
def _q(v) -> str:
    """Literal Cypher an toàn (chuỗi, số, list)."""
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_q(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v).replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")
    return f"'{s}'"


def to_cypher(kb: dict) -> str:
    L = []
    m = kb["meta"]
    L += ["// ============================================================",
          "// KB_diabet — Knowledge Graph bệnh tiểu đường cho GraphRAG",
          f"// Sinh tự động lúc {m['built_at']} bởi scripts/build_kb.py",
          f"// {m['counts']}",
          "// Nạp vào Neo4j:  cypher-shell -u neo4j -p <pass> -f db_diabet.cypher",
          "//            hoặc python -m scripts.load_neo4j",
          "// ============================================================", "",
          "// ---- 0. Xóa dữ liệu KB cũ (chỉ các nhãn của KB này)",
          "MATCH (n) WHERE n:Source OR n:Chunk OR n:Entity DETACH DELETE n;", "",
          "// ---- 1. Ràng buộc & chỉ mục",
          "CREATE CONSTRAINT source_id IF NOT EXISTS FOR (s:Source) REQUIRE s.id IS UNIQUE;",
          "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE;",
          "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;",
          "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text, c.section];",
          "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.name_vi];", "",
          "// ---- 2. Nguồn (3 link + PDF)"]
    for s in kb["sources"]:
        L.append(f"MERGE (s:Source {{id: {_q(s['id'])}}}) SET s.type = {_q(s['type'])}, s.url = {_q(s['url'])}, "
                 f"s.title = {_q(s['title'])}, s.publisher = {_q(s['publisher'])}, s.sha256 = {_q(s['sha256'])};")
    L += ["", "// ---- 3. Thực thể y khoa (nhãn :Entity + nhãn loại)"]
    for e in kb["entities"]:
        L.append(f"MERGE (e:Entity:{e['type']} {{id: {_q(e['id'])}}}) SET e.name = {_q(e['name'])}, "
                 f"e.name_vi = {_q(e['name_vi'])}, e.aliases_en = {_q(e['aliases_en'])}, e.aliases_vi = {_q(e['aliases_vi'])};")
    L += ["", "// ---- 4. Chunk văn bản + liên kết nguồn"]
    prev = {}
    for c in kb["chunks"]:
        L.append(f"MERGE (c:Chunk {{id: {_q(c['id'])}}}) SET c.text = {_q(c['text'])}, c.section = {_q(c['section'])}, "
                 f"c.order = {c['order']} WITH c MATCH (s:Source {{id: {_q(c['source_id'])}}}) MERGE (c)-[:FROM_SOURCE]->(s);")
        if c["source_id"] in prev:
            L.append(f"MATCH (a:Chunk {{id: {_q(prev[c['source_id']])}}}), (b:Chunk {{id: {_q(c['id'])}}}) MERGE (a)-[:NEXT]->(b);")
        prev[c["source_id"]] = c["id"]
    L += ["", "// ---- 5. Chunk MENTIONS Entity"]
    for c in kb["chunks"]:
        if c["mentions"]:
            L.append(f"MATCH (c:Chunk {{id: {_q(c['id'])}}}) UNWIND {_q(c['mentions'])} AS eid "
                     f"MATCH (e:Entity {{id: eid}}) MERGE (c)-[:MENTIONS]->(e);")
    L += ["", "// ---- 6. Quan hệ tri thức (có bằng chứng & nguồn)"]
    for r in kb["relations"]:
        ev = [e["chunk_id"] for e in r["evidence"]]
        quote = r["evidence"][0]["sentence"] if r["evidence"] else ""
        L.append(f"MATCH (a:Entity {{id: {_q(r['src'])}}}), (b:Entity {{id: {_q(r['dst'])}}}) "
                 f"MERGE (a)-[r:{r['rel']}]->(b) SET r.support = {r['support']}, r.evidence = {_q(ev)}, "
                 f"r.sources = {_q(r['sources'])}, r.quote = {_q(quote)};")
    L += ["", "// ---- Kiểm tra nhanh:",
          "// MATCH (d:Disease {id:'type2'})-[r:HAS_RISK_FACTOR]->(x) RETURN d,r,x ORDER BY r.support DESC;",
          "// MATCH p=(s:Source)<-[:FROM_SOURCE]-(:Chunk)-[:MENTIONS]->(:Symptom) RETURN p LIMIT 50;", ""]
    return "\n".join(L)


def save_json(kb: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kb, ensure_ascii=False, indent=1), encoding="utf-8")
