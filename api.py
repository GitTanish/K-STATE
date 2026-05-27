import asyncio
import json
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from caching import CacheTier, cache_manager
from evaluation.experience_store import metrics_logger
from graph import app as crag_app
from graph import build_initial_state
from models import QueryRequest, QueryResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


api = FastAPI(
    title="CRAG API",
    description="RAG system with hybrid retrieval and agentic search",
    version="2.0.0",
    lifespan=lifespan,
)

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
UI_HTML = BASE_DIR / "UserInterface" / "k_state_corrective_rag_runner.html"


@api.middleware("http")
async def timeout_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except HTTPException:
        raise
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )


@api.get("/")
async def root():
    return {
        "service": "CRAG API",
        "status": "healthy",
        "cache_enabled": cache_manager.enabled,
        "version": "2.0.0",
    }


@api.get("/gui", response_class=HTMLResponse)
async def gui():
    if not UI_HTML.exists():
        raise HTTPException(status_code=404, detail="UI HTML not found")
    return UI_HTML.read_text(encoding="utf-8")


@api.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    start_time = time.time()

    if not request.question or len(request.question.strip()) < 3:
        raise HTTPException(status_code=400, detail="Question must be at least 3 characters")

    cached = None
    if request.use_cache and cache_manager.enabled:
        cached = cache_manager.get(request.question)

    if cached:
        return QueryResponse(
            question=request.question,
            answer=cached.answer,
            verdict=cached.verdict,
            reason="Cached response",
            agentic_turns=cached.agentic_turns,
            cached=True,
            latency_ms=(time.time() - start_time) * 1000,
        )

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: crag_app.invoke(build_initial_state(request.question)),
        )

        response = QueryResponse(
            question=request.question,
            answer=result.get("answer", "No answer generated"),
            verdict=result.get("verdict", "UNKNOWN"),
            reason=result.get("reason", ""),
            agentic_turns=result.get("agentic_turns", 0),
            cached=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=result.get("total_tokens", 0),
        )

        try:
            metrics_logger.log_query(result, latency_ms=response.latency_ms)
        except Exception:
            pass

        if request.use_cache and cache_manager.enabled:
            background_tasks.add_task(
                cache_manager.set,
                request.question,
                response,
                CacheTier.HOT,
            )

        return response
    except Exception as exc:
        print(f"Error processing query: {exc}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")


@api.post("/query/stream")
async def query_stream(request: QueryRequest):
    async def generate():
        start_time = time.time()

        def emit(payload: dict) -> str:
            return f"data: {json.dumps(payload)}\n\n"

        if not request.question or len(request.question.strip()) < 3:
            yield emit({"type": "error", "message": "Question must be at least 3 characters"})
            return

        yield emit({"type": "start"})
        yield emit({"type": "stage", "node": "cache_check"})

        cached = None
        if request.use_cache and cache_manager.enabled:
            cached = cache_manager.get(request.question)

        if cached:
            response = QueryResponse(
                question=request.question,
                answer=cached.answer,
                verdict=cached.verdict,
                reason="Cached response",
                agentic_turns=cached.agentic_turns,
                cached=True,
                latency_ms=(time.time() - start_time) * 1000,
            )
            yield emit({"type": "cache_hit"})
            yield emit({"type": "result", "payload": response.model_dump()})
            yield emit({"type": "end"})
            return

        initial_state = build_initial_state(request.question)
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def push(item: dict | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def run_stream() -> None:
            try:
                if hasattr(crag_app, "stream"):
                    for event in crag_app.stream(initial_state, stream_mode="updates"):
                        push(event)
                else:
                    result = crag_app.invoke(initial_state)
                    push({"__final__": result})
            except Exception as exc:
                push({"__error__": str(exc), "__traceback__": traceback.format_exc()})
            finally:
                push(None)

        loop.run_in_executor(None, run_stream)

        final_state = dict(initial_state)
        while True:
            event = await queue.get()
            if event is None:
                break
            if "__error__" in event:
                yield emit({"type": "error", "message": event.get("__error__", "Stream error")})
                return
            if "__final__" in event:
                if isinstance(event["__final__"], dict):
                    final_state.update(event["__final__"])
                break
            if isinstance(event, dict):
                for node_name, node_update in event.items():
                    yield emit({"type": "stage", "node": node_name})
                    if isinstance(node_update, dict):
                        final_state.update(node_update)
                        verdict = node_update.get("verdict")
                        if verdict:
                            yield emit({"type": "verdict", "verdict": verdict})

        try:
            response = QueryResponse(
                question=request.question,
                answer=final_state.get("answer", "No answer generated"),
                verdict=final_state.get("verdict", "UNKNOWN"),
                reason=final_state.get("reason", ""),
                agentic_turns=final_state.get("agentic_turns", 0),
                cached=False,
                latency_ms=(time.time() - start_time) * 1000,
                tokens_used=final_state.get("total_tokens", 0),
            )

            try:
                metrics_logger.log_query(final_state, latency_ms=response.latency_ms)
            except Exception:
                pass

            if request.use_cache and cache_manager.enabled:
                try:
                    cache_manager.set(request.question, response, CacheTier.HOT)
                except Exception:
                    pass

            payload = response.model_dump() if hasattr(response, "model_dump") else response.dict()
            yield emit({"type": "result", "payload": payload})
            yield emit({"type": "end"})
        except Exception as exc:
            yield emit({"type": "error", "message": str(exc)})

    return StreamingResponse(generate(), media_type="text/event-stream")


@api.get("/cache/stats")
async def cache_stats():
    return cache_manager.get_stats()


@api.delete("/cache/{tier}")
async def clear_cache(tier: str):
    valid_tiers = ["hot", "warm", "cold", "session"]
    if tier not in valid_tiers:
        raise HTTPException(400, f"Invalid tier. Use: {valid_tiers}")

    cache_manager.clear_tier(CacheTier(tier.upper()))
    return {"message": f"Cleared {tier} cache"}


@api.get("/health")
async def health():
    return {
        "status": "healthy",
        "redis": cache_manager.enabled,
        "graph": "loaded",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:api",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
