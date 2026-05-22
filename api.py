import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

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


@api.get("/")
async def root():
    return {
        "service": "CRAG API",
        "status": "healthy",
        "cache_enabled": cache_manager.enabled,
        "version": "2.0.0",
    }


@api.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    start_time = time.time()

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
        raise HTTPException(status_code=500, detail=str(exc))


@api.post("/query/stream")
async def query_stream(request: QueryRequest):
    async def generate():
        yield "data: {\"type\": \"start\"}\n\n"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: crag_app.invoke(build_initial_state(request.question)),
        )

        for chunk in result.get("answer", "").split():
            yield f"data: {{\"type\": \"token\", \"content\": \"{chunk}\"}}\n\n"

        yield "data: {\"type\": \"end\"}\n\n"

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
