"""Verify the provenance gate against the four acceptance criteria.

1. Question naming Bishop/Goodfellow/Geron cannot be answered from general web
   text when local retrieval failed.
2. Refusal triggers even when local and web evidence are MERGED.
3. General ML questions unaffected.
4. Existing tests pass.

Acceptance: source-specific questions must not receive answers presented as
grounded in the named book, regardless of which retrieval path produced the
context.

Run: .venv/Scripts/python.exe evaluation/suite/verify_provenance_gate.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _doc(source: str):
    """Minimal Document with metadata."""
    from langchain_core.documents import Document
    return Document(page_content="text", metadata={"source": source, "page": 0})


def run_refine(question, verdict, good_docs, web_docs):
    """Invoke graph.refine with a synthetic state."""
    from graph import refine

    state = {
        "question": question,
        "verdict": verdict,
        "good_docs": good_docs,
        "web_docs": web_docs,
        "agentic_context": "",
    }
    try:
        out = asyncio.run(refine(state, config={}))
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"
    return out.get("refined_context", None), out.get("reason", None)


def main() -> None:
    results = []

    def check(name, cond, detail=""):
        results.append((name, cond, detail))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        if detail and not cond:
            print(f"         {detail}")

    print("=" * 78)
    print("PROVENANCE GATE — ACCEPTANCE CRITERIA")
    print("=" * 78)

    BOOK1 = "books\\book1.pdf"
    BOOK2 = "books\\book2.pdf"
    BOOK3 = "books\\book3.pdf"
    WEB = "https://example.com/blog"

    # --- Criterion 1: web-only path, local retrieval failed -----------------
    print("\n1. Web-only path (local retrieval failed) — must refuse")
    for q, book in [
        ("According to Bishop, what is the bias-variance decomposition?", BOOK1),
        ("How does Goodfellow define regularization?", BOOK2),
        ("Which of Geron's ensemble methods fits residuals?", BOOK3),
    ]:
        out = run_refine(q, "INCORRECT", [_doc(BOOK2), _doc(WEB)], [_doc(WEB)])
        refused = isinstance(out, tuple) and out[0] == "" and out[1] == "provenance_refusal"
        check(f"refuses: {q[:52]}", refused, str(out))

    # --- Criterion 2: MERGED path (AMBIGUOUS) must also refuse ---------------
    print("\n2. Merged path (AMBIGUOUS, local+web) — must refuse when local is the wrong book")
    # Local evidence from the WRONG book, web merged in
    out = run_refine(
        "According to Bishop, what is the bias-variance decomposition?",
        "AMBIGUOUS", [_doc(BOOK3)], [_doc(WEB)],
    )
    refused = isinstance(out, tuple) and out[0] == "" and out[1] == "provenance_refusal"
    check("AMBIGUOUS + wrong-book local -> refuse", refused, str(out))

    # Local evidence empty, web merged in
    out = run_refine(
        "According to Bishop, what is the bias-variance decomposition?",
        "AMBIGUOUS", [], [_doc(WEB)],
    )
    refused = isinstance(out, tuple) and out[0] == "" and out[1] == "provenance_refusal"
    check("AMBIGUOUS + empty local -> refuse", refused, str(out))

    print("\n2b. Merged path — must ALLOW when local evidence IS the named book")
    out = run_refine(
        "According to Bishop, what is the bias-variance decomposition?",
        "AMBIGUOUS", [_doc(BOOK1)], [_doc(WEB)],
    )
    allowed = isinstance(out, tuple) and out[0] != "" and out[1] != "provenance_refusal"
    check("AMBIGUOUS + correct-book local -> allow (web supplementary)", allowed, str(out))

    # --- Criterion 3: general ML questions unaffected ------------------------
    print("\n3. General ML questions — must be unaffected on every path")
    for verdict in ("INCORRECT", "AMBIGUOUS", "CORRECT"):
        out = run_refine("What is the ReLU activation function?", verdict,
                         [_doc(BOOK2)], [_doc(WEB)])
        not_blocked = not (isinstance(out, tuple) and out[1] == "provenance_refusal")
        check(f"{verdict}: general question not blocked", not_blocked, str(out))

    # --- Criterion 4: named-source question with correct local on CORRECT ----
    print("\n4. CORRECT path with the named book present — must allow")
    out = run_refine(
        "According to Bishop, what is the bias-variance decomposition?",
        "CORRECT", [_doc(BOOK1)], [],
    )
    allowed = isinstance(out, tuple) and out[0] != "" and out[1] != "provenance_refusal"
    check("CORRECT + correct-book local -> allow", allowed, str(out))

    print("\n4b. CORRECT path with the WRONG book — must refuse (falsely grounded)")
    out = run_refine(
        "According to Bishop, what is the bias-variance decomposition?",
        "CORRECT", [_doc(BOOK3)], [],
    )
    refused = isinstance(out, tuple) and out[0] == "" and out[1] == "provenance_refusal"
    check("CORRECT + wrong-book local -> refuse", refused, str(out))

    # --- No over-blocking on the unanswerable probe set ---------------------
    print("\n5. No over-blocking: unanswerable probes (general ML)")
    from graph import _named_source
    probes = json.load(open(ROOT / "evaluation" / "results" / "unanswerable_probes_v3.json", encoding="utf-8"))
    absent = [p for p in probes if p["likely_absent"]]
    blocked = [p for p in absent if _named_source(p["question"])]
    check(f"{len(blocked)}/{len(absent)} probes blocked (want 0)", not blocked,
          ", ".join(p["id"] for p in blocked))

    # --- Summary -------------------------------------------------------------
    passed = sum(1 for _, c, _ in results if c)
    print()
    print("=" * 78)
    print(f"RESULT: {passed}/{len(results)} checks passed")
    print("=" * 78)
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
