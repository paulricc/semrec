"""FastAPI app factory for ``/v1`` (§11)."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from semrec.config.schema import ServeConfig
from semrec.serve.recommender import PackagedRecommender, ServingRecommender
from semrec.serve.schemas import ItemResponse, RecommendedItem, RecommendRequest, RecommendResponse
from semrec.serve.telemetry import Telemetry
from semrec.utils.logging import configure_logging, get_logger

log = get_logger("semrec.serve")


def create_app(recommender: ServingRecommender | None = None, cfg: ServeConfig | None = None) -> FastAPI:
    """Build the app. Pass a ``recommender`` to inject a fake (tests); otherwise load the
    packaged model from ``SEMREC_MODEL_DIR`` at startup and warm it up."""
    cfg = cfg or ServeConfig()
    tel = Telemetry()
    state: dict[str, object] = {"rec": recommender, "ready": False}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(json_logs=os.environ.get("SEMREC_LOG_JSON") == "1")
        rec = state["rec"]
        if rec is None:
            model_dir = os.environ.get("SEMREC_MODEL_DIR") or cfg.model_dir
            if not model_dir:
                log.error("no_model_dir", hint="set SEMREC_MODEL_DIR")
            else:
                rec = PackagedRecommender(Path(model_dir))
                state["rec"] = rec
        if rec is not None:
            await asyncio.get_running_loop().run_in_executor(None, rec.warmup)  # type: ignore[attr-defined]
            state["ready"] = True
            log.info("model_ready", version=rec.model_version)  # type: ignore[attr-defined]
        yield

    app = FastAPI(title="semrec", version="1", lifespan=lifespan)
    app.state.telemetry = tel

    @app.middleware("http")
    async def request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        structlog.contextvars.bind_contextvars(request_id=rid)
        try:
            resp = await call_next(request)
        except Exception:
            tel.errors.labels(type="unhandled").inc()
            log.exception("unhandled_error")
            resp = JSONResponse({"detail": "internal error"}, status_code=500)
        finally:
            structlog.contextvars.clear_contextvars()
        resp.headers["x-request-id"] = rid
        return resp

    def _rec() -> ServingRecommender:
        rec = state["rec"]
        if rec is None or not state["ready"]:
            raise HTTPException(status_code=503, detail="model not ready")
        return rec  # type: ignore[return-value]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        """Readiness: model loaded and warmup inference succeeded."""
        _rec()
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus exposition."""
        return Response(tel.render(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/items/{item_id}", response_model=ItemResponse)
    def get_item(item_id: int) -> ItemResponse:
        """Catalog entry (title, genres, SID)."""
        it = _rec().item(item_id)
        if it is None:
            raise HTTPException(status_code=404, detail="unknown item")
        return it

    @app.get("/v1/search")
    def search(q: str, limit: int = 20) -> list[dict[str, object]]:
        """Title search used by the demo."""
        return [{"item_id": i, "title": t} for i, t in _rec().search(q, min(limit, 50))]

    @app.post("/v1/recommend", response_model=RecommendResponse)
    async def recommend(req: RecommendRequest) -> RecommendResponse:
        """Next-item recommendations with popularity fallback."""
        rec = _rec()
        t0 = time.perf_counter()
        history = req.history
        reason: str | None = None
        if req.user_id is not None:
            history = rec.known_user_history(req.user_id)
            if history is None:
                reason = "unknown_user"
                history = []
        assert history is not None
        valid = [i for i in history if rec.known_item(i)]
        if len(valid) != len(history):
            log.warning("dropped_unknown_items", dropped=len(history) - len(valid))
        valid = valid[-cfg.max_history :]
        scored: list[tuple[int, str, float, list[int]]] = []
        if not valid:
            reason = reason or "empty_history"
        else:
            loop = asyncio.get_running_loop()
            try:
                scored = await asyncio.wait_for(
                    loop.run_in_executor(None, rec.recommend, valid, req.k, req.exclude_seen),
                    timeout=cfg.timeout_s,
                )
            except TimeoutError:
                reason = "timeout"
            except Exception:
                tel.errors.labels(type="generation").inc()
                log.exception("generation_failed")
                reason = "error"
        if reason is not None or not scored:
            if not cfg.fallback_enabled:
                raise HTTPException(status_code=503, detail=f"generation unavailable ({reason})")
            reason = reason or "empty_result"
            tel.fallbacks.labels(reason=reason).inc()
            scored = rec.popular(req.k, set(valid) if req.exclude_seen else set())
        dt = time.perf_counter() - t0
        tel.latency.observe(dt)
        tel.requests.labels(status="fallback" if reason else "ok").inc()
        log.info(
            "recommend",
            k=req.k,
            n_history=len(valid),
            fallback=reason,
            latency_ms=round(dt * 1000, 1),
        )
        return RecommendResponse(
            items=[RecommendedItem(item_id=i, title=t, score=s, sid=sid) for i, t, s, sid in scored],
            model_version=rec.model_version,
            fallback_used=reason is not None,
            latency_ms=dt * 1000,
        )

    return app


def main() -> None:  # pragma: no cover - process entry point
    """``python -m semrec.serve.app``"""
    import uvicorn

    from semrec.config import load_serve_config

    cfg = load_serve_config()
    uvicorn.run(create_app(cfg=cfg), host=cfg.host, port=int(os.environ.get("PORT", cfg.port)))


if __name__ == "__main__":  # pragma: no cover
    main()
