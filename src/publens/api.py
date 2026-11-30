"""HTTP API and the single-page web UI (served from publens/web, no build step, no CDN).

    GET /                         the app
    GET /api/status               corpus, index, models, overview profiles, startup progress
    GET /api/examples             benchmark questions from the corpus + plain-language examples
    GET /api/search?q=...         ranked abstracts with per-stage provenance (and gold labels)
    GET /api/overview/stream      the AI overview as Server-Sent Events (draft, verifying, done)
    POST /api/overview            the same, as one JSON response
    GET /api/pubmed?q=...         PubMed's own Best Match top 10 for the same question (live)
    GET /api/doc/{doc_id}         one document
    GET /api/eval                 retrieval evaluation tables (this corpus + WS2's NFCorpus run)
    GET /api/docs                 interactive API documentation (OpenAPI)
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .settings import REPO_ROOT

WEB = Path(__file__).parent / "web"


class OverviewRequest(BaseModel):
    question: str
    doc_ids: list[str]
    profile: str | None = None
    top_k: int | None = None


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def create_app(service) -> FastAPI:
    app = FastAPI(title="PubLens", version=__version__, docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/api/status")
    def status():
        return service.status()

    @app.get("/api/examples")
    def examples(n: int = 8, seed: int | None = None):
        return service.examples(n, seed)

    @app.get("/api/search")
    def search(q: str, mode: str = "publens", k: int | None = None,
               rerank_depth: int | None = None, year_min: int | None = None,
               year_max: int | None = None, qid: str | None = None):
        try:
            return service.search(q, mode=mode, k=k, rerank_depth=rerank_depth,
                                  year_min=year_min, year_max=year_max, qid=qid or None)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/doc/{doc_id}")
    def document(doc_id: str):
        doc = service.corpus.doc(doc_id)
        if doc is None:
            raise HTTPException(404, f"No document {doc_id}")
        return doc

    @app.get("/api/overview/stream")
    def overview_stream(q: str, ids: str, profile: str | None = None, top_k: int | None = None):
        doc_ids = [i for i in ids.split(",") if i.strip()]
        events: queue.Queue = queue.Queue()

        def worker():
            try:
                result = service.overview(q, doc_ids, profile, top_k,
                                          on_event=lambda stage, info: events.put({"type": stage, **info}))
                events.put({"type": "done", "result": result})
            except Exception as exc:   # reported to the UI, which offers another profile
                events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                events.put(None)

        threading.Thread(target=worker, name="publens-overview", daemon=True).start()

        def stream():
            yield _sse({"type": "start", "abstracts": min(len(doc_ids), top_k or len(doc_ids)),
                        "profile": profile or service.settings.overview.profile})
            while True:
                try:
                    item = events.get(timeout=10)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    return
                yield _sse(item)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/overview")
    def overview(req: OverviewRequest):
        try:
            return service.overview(req.question, req.doc_ids, req.profile, req.top_k)
        except Exception as exc:
            raise HTTPException(502, f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/pubmed")
    def pubmed(q: str, qid: str | None = None):
        if not service.settings.app.pubmed_compare:
            raise HTTPException(404, "PubMed comparison is turned off (app.pubmed_compare)")
        try:
            return service.pubmed_compare(q, qid or None)
        except Exception as exc:
            raise HTTPException(502, f"PubMed is not reachable: {exc}") from exc

    @app.get("/api/eval")
    def evaluation():
        out = {"corpus": None, "reference": None}
        latest = REPO_ROOT / "results" / "retrieval" / service.corpus.name / "latest.json"
        if latest.exists():
            out["corpus"] = json.loads(latest.read_text(encoding="utf-8"))
        ref = REPO_ROOT / "data" / "reference" / "metrics.json"
        if ref.exists():
            out["reference"] = json.loads(ref.read_text(encoding="utf-8"))
        return out

    return app
