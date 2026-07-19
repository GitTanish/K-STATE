import argparse
import json
import sys
from typing import Any, Dict

import requests
from rich.console import Console
from rich.table import Table

from graph import app as crag_app
from graph import build_initial_state


console = Console()


def run_direct(question: str) -> Dict[str, Any]:
    return crag_app.invoke(build_initial_state(question))


def run_api(question: str, api_url: str) -> Dict[str, Any]:
    response = requests.post(f"{api_url}/query", json={"question": question, "use_cache": True})
    response.raise_for_status()
    return response.json()


def print_result(result: Dict[str, Any]) -> None:
    verdict = result.get("verdict", "UNKNOWN")
    table = Table(title="Retrieval Info", box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Verdict", verdict)
    table.add_row("Cached", "Yes" if result.get("cached") else "No")
    table.add_row("Latency", f"{result.get('latency_ms', 0):.0f}ms")
    table.add_row("Agentic Turns", str(result.get("agentic_turns", 0)))
    console.print(table)
    console.print(result.get("answer", ""))


def interactive_cli(api_url: str, mode: str) -> None:
    while True:
        question = console.input("\nYour question (or 'q' to quit): ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            return

        # Guard against blank input reaching the graph/API. Without this,
        # an empty question flows all the way into web_search_docs(""),
        # DuckDuckGo rejects the empty query, and tenacity's @retry on
        # web_search_docs exhausts into an unhandled-looking RetryError.
        if not question:
            console.print("[dim]Please enter a question (or 'q' to quit).[/]")
            continue

        try:
            if mode == "api":
                result = run_api(question, api_url)
            else:
                result = run_direct(question)
            print_result(result)
        except Exception as exc:
            console.print(f"Error: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cli", "api", "direct"], default="cli")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--question", default="")
    args = parser.parse_args()

    if args.mode == "api":
        if args.question:
            if not args.question.strip():
                console.print("--question cannot be empty/whitespace")
                sys.exit(1)
            result = run_api(args.question, args.api_url)
            print(json.dumps(result, indent=2))
        else:
            interactive_cli(args.api_url, mode="api")
        return

    if args.mode == "direct":
        if not args.question or not args.question.strip():
            console.print("Provide --question for direct mode")
            sys.exit(1)
        result = run_direct(args.question)
        print(json.dumps(result, indent=2))
        return

    interactive_cli(args.api_url, mode="direct")


if __name__ == "__main__":
    main()