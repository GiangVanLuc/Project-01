"""Endpoint GraphRAG (BƯỚC 4 – demo). Dùng chung trong app chính hoặc chạy riêng:

    python -m uvicorn app.graphrag.api:standalone --port 8010     # không cần PyTorch
"""
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from ..config import ROOT
from .engine import get_graphrag

router = APIRouter()
PAGE = ROOT / "app" / "web" / "graphrag.html"


@router.get("/graphrag", include_in_schema=False)
def graphrag_page():
    return FileResponse(str(PAGE))


@router.get("/api/graphrag/ask", tags=["GraphRAG"])
def graphrag_ask(q: str = Query(..., min_length=2, max_length=500), k: int = Query(4, ge=1, le=8),
                 llm: bool = True):
    """Hỏi đáp GraphRAG trên KB_diabet (Neo4j nếu đang chạy, nếu không dùng bản JSON cục bộ)."""
    try:
        return get_graphrag().ask(q, k=k, use_llm=llm)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc))


@router.get("/api/graphrag/stats", tags=["GraphRAG"])
def graphrag_stats():
    g = get_graphrag()
    return {**g.stats(), "sources": list(g.sources.values()),
            "fallback_reason": getattr(g.store, "fallback_reason", None)}


standalone = FastAPI(title="KB_diabet GraphRAG demo")
standalone.include_router(router)


@standalone.get("/", include_in_schema=False)
def _root():
    return FileResponse(str(PAGE))
