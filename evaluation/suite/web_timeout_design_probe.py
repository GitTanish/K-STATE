"""Is the web-path slowness inherent, or a design defect? Decided locally, no network.

graph.py:100 does:

    return await asyncio.wait_for(asyncio.to_thread(_run), timeout=config.web_timeout_s)

`asyncio.to_thread` submits to the loop's default ThreadPoolExecutor, which is
BOUNDED (min(32, cpu_count+4)). `wait_for` cancels the awaitable, NOT the thread.
So when DDGS blocks - which it does, it retries/backoffs against a rate-limited
endpoint - the coroutine raises TimeoutError and the caller moves on, but the
worker thread stays blocked forever and is never reclaimed.

Two consequences, and the second is the serious one:

  1. The timeout is cosmetic. It bounds what the CALLER waits, not the work.
  2. Each hang permanently consumes one pool slot. After `max_workers` hangs the
     pool is exhausted and every later `to_thread` call queues forever. That is
     not slowness, it is a permanent deadlock of the whole event loop for
     anything else that uses to_thread - including retrieval.py's
     `asyncio.to_thread(hybrid_retriever.hybrid_search, q)` on the main RAG path,
     which runs on EVERY query.

This script proves it with pure CPU sleeping functions: no network, no API, no
DDGS. `_run` below is the same shape as `_ddg_text._run` - a blocking call in a
thread with a timeout wrapped around the await.

Run: python evaluation/suite/web_timeout_design_probe.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def default_max_workers() -> int:
    return min(32, (os.cpu_count() or 1) + 4)


async def probe() -> dict:
    loop = asyncio.get_running_loop()
    # Force the default executor into existence with the production bound.
    loop.set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=default_max_workers())
    )

    def blocking_forever() -> str:
        # Stands in for DDGS retrying/backing off. Never returns.
        threading.Event().wait()
        return "unreachable"

    workers = default_max_workers()
    print("default executor max_workers : %d" % workers)
    print()

    # --- Phase 1: each call returns promptly, so the timeout LOOKS like it works
    print("PHASE 1 - %d hung searches, each with a 0.05s timeout" % workers)
    t0 = time.monotonic()
    for i in range(workers):
        try:
            await asyncio.wait_for(asyncio.to_thread(blocking_forever), timeout=0.05)
        except asyncio.TimeoutError:
            pass
    elapsed = time.monotonic() - t0
    print("  %d calls returned in %.2fs total (%.3fs each) - the timeout 'works'"
          % (workers, elapsed, elapsed / workers))
    print()

    # --- Phase 2: are the threads actually gone?
    live = threading.active_count() - 1  # minus this thread
    print("PHASE 2 - thread accounting after those %d timeouts" % workers)
    print("  live non-main threads       : %d" % live)
    print("  -> the %d hung workers were NEVER reclaimed" % workers
          if live >= workers else
          "  -> threads appear reclaimed (%d live)" % live)
    print()

    # --- Phase 3: does the shared pool still serve anyone?
    print("PHASE 3 - can the SAME pool still run the main RAG retrieval path?")
    print("  (retrieval.py does asyncio.to_thread(hybrid_retriever.hybrid_search, q)")
    print("   on every query - same default executor)")

    def quick() -> str:
        return "retrieval-ok"

    t1 = time.monotonic()
    try:
        got = await asyncio.wait_for(asyncio.to_thread(quick), timeout=2.0)
        dt = time.monotonic() - t1
        print("  trivial to_thread returned %r in %.3fs -> pool still has capacity"
              % (got, dt))
        healthy = True
    except asyncio.TimeoutError:
        print("  trivial to_thread TIMED OUT after 2.0s -> POOL EXHAUSTED")
        print("  Every to_thread caller now queues forever, including")
        print("  hybrid_search on the production query path.")
        healthy = False

    print()
    print("=" * 70)
    print("VERDICT: %s" % (
        "design defect confirmed - timeout does not reclaim the thread, and the"
        if not healthy else
        "defect partially demonstrated - threads leak but the pool still copes"))
    if not healthy:
        print("The pool is bounded and the hang is unbounded, so N hangs brick the")
        print("loop for every other to_thread caller. Fixing this is a correctness")
        print("fix, not an optimisation.")
    print("=" * 70)
    return {"max_workers": workers, "live_threads_after": live, "pool_healthy": healthy}


if __name__ == "__main__":
    result = asyncio.run(probe())
    sys.exit(0 if result["pool_healthy"] else 1)
