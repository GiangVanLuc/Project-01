"""BƯỚC 1 + 2: Tạo KB_diabet (Knowledge Graph) từ các trang web + PDF trong sources.json và xuất file Cypher cho Neo4j.

    python -m scripts.build_kb                      # dùng cache data/kb/raw nếu đã tải
    python -m scripts.build_kb --refresh            # tải lại nguồn từ Internet
    python -m scripts.build_kb --out D:\\kb\\db_diabet.cypher
    python -m scripts.build_kb --add-pdf C:\\tai_lieu\\abc.pdf --pdf-url https://...   # thêm PDF tùy ý

Kết quả:
    data/kb/kb_diabet.json      KB dạng JSON (GraphRAG dùng khi chưa bật Neo4j)
    data/kb/db_diabet.cypher    script Cypher (bản trong project)
    C:\\db_diabet.cypher         bản theo yêu cầu (nếu không ghi được ổ C:\\ gốc → C:\\db_diabet\\db_diabet.cypher)
"""
import argparse
import json
import shutil
from pathlib import Path

from app.config import DATA
from app.graphrag.builder import build_kb, save_json, to_cypher

KB_DIR = DATA / "kb"


def write_cypher(text: str, targets: list[Path]) -> list[Path]:
    written = []
    for t in targets:
        try:
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(text, encoding="utf-8")
            written.append(t)
        except OSError as exc:
            if str(t).lower() == r"c:\db_diabet.cypher":
                alt = Path(r"C:\db_diabet\db_diabet.cypher")
                print(f"  ! Không ghi được {t} ({exc.__class__.__name__}); dùng {alt}")
                written += write_cypher(text, [alt])
            else:
                print(f"  ! Không ghi được {t}: {exc}")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="tải lại nguồn")
    ap.add_argument("--out", default=r"C:\db_diabet.cypher", help="đường dẫn file Cypher xuất ra")
    ap.add_argument("--add-pdf", help="thêm 1 file PDF cục bộ làm nguồn")
    ap.add_argument("--pdf-url", default="", help="URL gốc của PDF thêm vào (để trích dẫn)")
    a = ap.parse_args()

    sources = json.loads((KB_DIR / "sources.json").read_text(encoding="utf-8"))
    if a.add_pdf:
        sources.append({"id": f"P{sum(s['type'] == 'pdf' for s in sources) + 1}", "type": "pdf",
                        "path": a.add_pdf, "url": a.pdf_url or Path(a.add_pdf).resolve().as_uri(),
                        "title": Path(a.add_pdf).stem, "publisher": "local PDF"})
    print("== Bước 1-2: tải & phân tích nguồn ==")
    rej = KB_DIR / "rejected_relations.json"
    kb = build_kb(sources, KB_DIR / "raw", refresh=a.refresh,
                  rejected=json.loads(rej.read_text(encoding="utf-8")) if rej.exists() else ())
    save_json(kb, KB_DIR / "kb_diabet.json")
    cypher = to_cypher(kb)
    files = write_cypher(cypher, [KB_DIR / "db_diabet.cypher", Path(a.out)])
    c = kb["meta"]["counts"]
    print(f"\n== KB_diabet: {c['sources']} nguồn | {c['chunks']} chunk | {c['entities']} thực thể | "
          f"{c['relations']} quan hệ ==")
    by_rel = {}
    for r in kb["relations"]:
        by_rel[r["rel"]] = by_rel.get(r["rel"], 0) + 1
    for k, v in sorted(by_rel.items(), key=lambda x: -x[1]):
        print(f"   {k:28s} {v}")
    print("\nĐã ghi:")
    for f in [KB_DIR / "kb_diabet.json", *files]:
        print("  -", f)


if __name__ == "__main__":
    main()
