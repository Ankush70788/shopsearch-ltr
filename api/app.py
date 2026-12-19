"""FastAPI search service.  Run: uvicorn api.app:app --port 8000  then GET /search?q=velvet+sofa"""
import sys
import time
from pathlib import Path

from fastapi import FastAPI, Query

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shopsearch.engine import SearchEngine  # noqa: E402

app = FastAPI(title="shopsearch-ltr", version="1.0")
_engine = None


def engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return _engine


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(10, ge=1, le=100)):
    eng = engine()
    t0 = time.perf_counter()
    hits = eng.search(q, k)
    took = (time.perf_counter() - t0) * 1000
    return {
        "query": q,
        "took_ms": round(took, 2),
        "results": [{**eng.describe(pid), "score": round(s, 4)} for pid, s in hits],
    }
