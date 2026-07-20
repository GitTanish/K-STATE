# main.py
import argparse
import asyncio
import logging
import os
import sys

import uvicorn

# Configure runtime engine logging metrics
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
    logger.info(f"Initializing local CLI test transaction for probe: '{question}'")
    
    # Secure runtime dependency imports locally inside runtime hooks
    from graph import app as crag_app
    from graph import build_initial_state
    
    # Formulate base state footprints
    initial_state = build_initial_state(question)
    
    try:
        # Direct execution cross validation using native asynchronous graph invocation
        logger.info("Traversing CRAG state graph nodes asynchronously...")
        result = await crag_app.ainvoke(initial_state)
        
        print("\n" + "="*50)
        print(f"PROBE QUESTION : {result.get('question')}")
        print(f"GRAPH VERDICT  : {result.get('verdict')}")
        print(f"ENGINE RESPONSE: {result.get('answer')}")
        print("="*50 + "\n")
        
    except Exception as err:
        logger.error(f"CLI Terminal Probe Pipeline Failure: {err}", exc_info=True)


def main():
    """Application bootstrapper."""
    args = parse_arguments()

    # Enforce token validation check constraints early before initializing client contexts
    if not os.getenv("CRAG_SECRET_TOKEN"):
        # Warn the context during terminal sessions, but enforce strictly when opening sockets
        if args.mode == "server":
            print(
                "CRITICAL STARTUP FAILURE: 'CRAG_SECRET_TOKEN' environment variable is missing. "
                "Execution aborted to prevent unauthenticated web listener exposures."
            )
            sys.exit(1)
        else:
            logger.warning("Running CLI without active CRAG_SECRET_TOKEN environment variable values.")

    if args.mode == "server":
        logger.info(f"Starting production asynchronous API server context on {args.host}:{args.port}")
        
        # Configure uvicorn using high-concurrency event loops (uvloop/httptools proxies)
        uvicorn.run(
            "api:app",
            host=args.host,
            port=args.port,
            workers=1,            # Set workers to 1 or spin via Gunicorn to prevent double init locks
            loop="asyncio",       # Use standard asyncio or 'uvloop' on Linux deployment images
            reload=False,         # Disabled in production environments to avoid multi-thread state resets
        )
    else:
        # Initialize loop lifecycle context manager to run command line probes
        asyncio.run(execute_cli_probe(args.question))


if __name__ == "__main__":
    main()