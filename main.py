# main.py
import argparse
import asyncio
import logging
import os
import sys
import uuid

import uvicorn
from dotenv import load_dotenv

# .env must be loaded BEFORE the fail-closed token check: server-mode boot
# validates os.getenv("CRAG_SECRET_TOKEN") directly, so an .env-only token
# would otherwise be invisible and the server would refuse to start.
load_dotenv()

# Configure runtime engine logging metrics once globally at the app entrypoint
logger = logging.getLogger("k_state.main")
logging.basicConfig(level=logging.INFO)


def parse_arguments() -> argparse.Namespace:
    """Parses system configuration command parameters."""
    parser = argparse.ArgumentParser(
        description="CRAG Engine Orchestration Entrypoint Protocol Launcher."
    )
    parser.add_argument(
        "--mode",
        choices=["server", "cli"],
        default="server",
        help="Execution space topology target. Launch production API server or run terminal tests.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Target IP socket boundary assignment for network bindings.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Network listening port binding vector.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="What is batch normalization?",
        help="CLI evaluation probe text string used if mode is set to cli.",
    )
    return parser.parse_args()


async def execute_cli_probe(question: str):
    """Executes a diagnostic local query directly against the async graph pipeline."""
    # 1. Deferred log formatting to optimize overhead processing windows
    logger.info("Initializing local CLI test transaction for probe: '%s'", question)
    
    # Secure runtime dependency imports locally inside runtime hooks (Lazy Loading)
    from graph import app as crag_app
    from graph import build_initial_state, init_checkpointer

    # Enable thread persistence inside this process's event loop
    await init_checkpointer()

    # Formulate base state footprints
    initial_state = build_initial_state(question)
    
    try:
        logger.info("Traversing CRAG state graph nodes asynchronously...")
        result = await crag_app.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": f"cli-{uuid.uuid4()}"}},
        )
        
        print("\n" + "="*50)
        print(f"PROBE QUESTION : {result.get('question')}")
        print(f"GRAPH VERDICT  : {result.get('verdict')}")
        print(f"ENGINE RESPONSE: {result.get('answer')}")
        print("="*50 + "\n")
        
    except Exception:
        # 4. Enforce clean non-zero exit signatures to alert continuous testing engines
        logger.exception("CLI terminal probe pipeline trace execution failed.")
        raise SystemExit(1)


def main():
    """Application bootstrapper."""
    args = parse_arguments()

    # Enforce token validation check constraints early before initializing client contexts
    if not os.getenv("CRAG_SECRET_TOKEN"):
        if args.mode == "server":
            print(
                "CRITICAL STARTUP FAILURE: 'CRAG_SECRET_TOKEN' environment variable is missing. "
                "Execution aborted to prevent unauthenticated web listener exposures."
            )
            sys.exit(1)
        else:
            logger.warning("Running CLI without active CRAG_SECRET_TOKEN environment variable values.")

    if args.mode == "server":
        # Deferred formatting used for server string metrics initialization
        logger.info("Starting production asynchronous API server context on %s:%s", args.host, args.port)
        
        # Configure uvicorn using high-concurrency event loops
        uvicorn.run(
            "api:app",
            host=args.host,
            port=args.port,
            workers=1,            # Fixed at 1 worker to ensure clean state machine and checkpoint memory isolation
            loop="asyncio",
            reload=False,         # Disabled in production environments to avoid multi-thread state resets
        )
    else:
        # Initialize loop lifecycle context manager to run command line probes
        asyncio.run(execute_cli_probe(args.question))


if __name__ == "__main__":
    main()