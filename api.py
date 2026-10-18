import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader

from caching import CacheTier, cache_manager
from graph import app as crag_app
from graph import build_initial_state, init_checkpointer, router as crag_router
from models import QueryRequest, QueryResponse

# Configure structured runtime logging
logger = logging.getLogger("k_state.api")
logging.basicConfig(level=logging.INFO)

UI_DIR = Path(__file__).resolve().parent / "UserInterface"

API_KEY_HEADER = APIKeyHeader(name="X-API-KEY", auto_error=False)

# 1. Defend Against Insecure Deployments: Enforce environment variables explicitly on initialization
SECRET_TOKEN = os.getenv("CRAG_SECRET_TOKEN")
if not SECRET_TOKEN:
    raise RuntimeError(
        "CRITICAL ERROR: 'CRAG_SECRET_TOKEN' environment variable is missing. "
        "Server startup terminated to prevent unauthorized fallback vulnerabilities."
    )


async def verify_api_key(api_key: str = Depends(API_KEY_HEADER)):
    """FastAPI Dependency Injection credential verification gate.
    
    4. Enforce Strict Authentication: Rejects missing (None) or mismatched keys uniformly.
    """
    if api_key != SECRET_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, 
            detail="Invalid or missing API security credentials."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Attach SQLite checkpoint persistence inside the server's running loop;
    # makes thread_id real across requests and process restarts.
    await init_checkpointer()
    yield


app = FastAPI(title="CRAG Async API Server", version="3.0.0", lifespan=lifespan)

# 5. Correct CORS Policies: Disabled credential passage to align cleanly with wildcard restrictions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Secure Global Exception Mapping Handlers ---

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code, 
        content={"error": "ClientRequestError", "detail": exc.detail}
    )


@app.exception_handler(Exception)
async def global_generic_exception_handler(request: Request, exc: Exception):
    """3. Eliminate Exception Leakage: Mask raw stack traces from client exposure while logging internally."""
    logger.error(f"UNHANDLED BACKGROUND SYSTEM EXCEPTION: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "InternalServerError"}
    )


@app.get("/")
async def root():
    return {"service": "CRAG Async API Engine", "status": "healthy", "cache_enabled": cache_manager.enabled}


@app.get("/health")
async def health():
    """Unauthenticated liveness probe for UI dashboards and orchestrators."""
    return {
        "status": "healthy",
        "service": "CRAG Async API Engine",
        "redis": cache_manager.enabled,
        "graph": True,
    }


@app.get("/ui", include_in_schema=False)
async def ui():
    """Serve the bundled lab research console - same origin as the API, so no CORS
    or file:// quirks can ever decouple frontend from backend again."""
    return FileResponse(UI_DIR / "k_state_lab_research_console.html")


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    # 2. Precision Latency Telemetry: Utilizing counter clocks for monotonic precision
    start_time = time.perf_counter()
    
    if not request.question or len(request.question.strip()) < 3:
        raise HTTPException(status_code=400, detail="Question must be at least 3 characters")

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
                latency_ms=(time.perf_counter() - start_time) * 1000,
            )

    session_id = request.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    # Execute workflow graph asynchronously on the single-thread event loop;
    # token usage measured as a router-level delta around the invocation.
    before = crag_router.usage_snapshot()
    result = await crag_app.ainvoke(
        build_initial_state(
            request.question,
            upper_th=request.upper_th,
            lower_th=request.lower_th,
            max_turns=request.max_turns,
        ),
        config=config,
    )
    after = crag_router.usage_snapshot()
    tokens_used = max(0, after["total"] - before["total"])

    raw_verdict = result.get("verdict")
    final_verdict = (
        raw_verdict
        if raw_verdict in ("CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED")
        else "UNSUPPORTED"
    )

    response = QueryResponse(
        question=request.question,
        answer=result.get("answer", "No answer generated"),
        verdict=final_verdict,
        reason=result.get("reason", ""),
        agentic_turns=result.get("agentic_turns", 0),
        cached=False,
        latency_ms=(time.perf_counter() - start_time) * 1000,
        tokens_used=tokens_used,
    )

    # Save to cache tier via a non-blocking background task worker
    if request.use_cache and cache_manager.enabled:
        background_tasks.add_task(cache_manager.set, request.question, response, CacheTier.HOT)

    return response


@app.post("/query/stream", dependencies=[Depends(verify_api_key)])
async def query_stream(request: QueryRequest):
    """Asynchronous Streaming endpoint using native Server-Sent Events (SSE)."""
    
    async def event_generator() -> AsyncGenerator[str, None]:
        def emit(event_type: str, data: dict) -> str:
            return f"data: {json.dumps({'type': event_type, **data})}\n\n"

        # Metrics accumulated across the stream so the terminal `result`
        # event carries the same telemetry contract as POST /query.
        start_time = time.perf_counter()
        before = crag_router.usage_snapshot()
        final_answer = ""
        final_reason = ""
        last_verdict = None
        agentic_turns = 0

        yield emit("start", {})
        initial_state = build_initial_state(
            request.question,
            upper_th=request.upper_th,
            lower_th=request.lower_th,
            max_turns=request.max_turns,
        )

        session_id = request.session_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": session_id}}

        try:
            # Cache tier parity with POST /query: a hit short-circuits the graph
            # entirely, so the client sees `cache_hit` instead of stage events.
            # Offloaded to a thread because the redis client is blocking.
            cached = None
            if request.use_cache and cache_manager.enabled:
                cached = await asyncio.to_thread(cache_manager.get, request.question)

            if cached is not None:
                yield emit("cache_hit", {})
                yield emit("result", {
                    "question": request.question,
                    "answer": cached.answer,
                    "verdict": cached.verdict,
                    "reason": "Cached response",
                    "agentic_turns": cached.agentic_turns,
                    "cached": True,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 1),
                    "tokens_used": 0,
                })
                yield emit("end", {})
                return

            # Dual-mode streaming:
            #   "updates"  -> node transitions, verdicts, final answers
            #   "messages" -> incremental LLM tokens (generate node only)
            async for mode, payload in crag_app.astream(
                initial_state, config=config, stream_mode=["updates", "messages"]
            ):
                if mode == "updates":
                    for node_name, node_update in payload.items():
                        yield emit("stage", {"node": node_name})
                        if isinstance(node_update, dict):
                            if "verdict" in node_update:
                                last_verdict = node_update["verdict"]
                                yield emit("verdict", {"verdict": node_update["verdict"]})
                            turns = node_update.get("agentic_turns")
                            if isinstance(turns, int) and turns > agentic_turns:
                                agentic_turns = turns
                            if node_update.get("answer"):
                                final_answer = node_update["answer"]
                            if node_update.get("reason"):
                                final_reason = node_update["reason"]
                elif mode == "messages":
                    msg_chunk, metadata = payload
                    if metadata.get("node") != "generate":
                        continue
                    if getattr(msg_chunk, "type", "") != "AIMessageChunk":
                        continue
                    piece = getattr(msg_chunk, "content", "")
                    if isinstance(piece, list):
                        piece = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in piece
                        )
                    if piece:
                        yield emit("token", {"content": piece})

            after = crag_router.usage_snapshot()
            final_verdict = (
                last_verdict
                if last_verdict in ("CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED")
                else "UNSUPPORTED"
            )
            answer = final_answer or "No answer generated"
            yield emit("result", {
                "question": request.question,
                "answer": answer,
                "verdict": final_verdict,
                "reason": final_reason,
                "agentic_turns": agentic_turns,
                "cached": False,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 1),
                "tokens_used": max(0, after["total"] - before["total"]),
            })
            yield emit("end", {})

            # StreamingResponse has no BackgroundTasks hook, so the write is
            # scheduled explicitly and never blocks the event loop.
            if request.use_cache and cache_manager.enabled:
                cached_response = QueryResponse(
                    question=request.question,
                    answer=answer,
                    verdict=final_verdict,
                    reason=final_reason,
                    agentic_turns=agentic_turns,
                    cached=False,
                    latency_ms=0.0,
                    tokens_used=None,
                )
                asyncio.create_task(
                    asyncio.to_thread(cache_manager.set, request.question, cached_response, CacheTier.HOT)
                )
        except Exception as err:
            logger.error(f"STREAM PROCESSING ERROR: {str(err)}", exc_info=True)
            yield emit("error", {})  # 3. Mask trace data in streaming channels

    return StreamingResponse(event_generator(), media_type="text/event-stream")
