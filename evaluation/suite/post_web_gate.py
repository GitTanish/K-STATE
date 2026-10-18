"""Post-web gate: sufficiency + provenance check after web search.

Architecture:
  Local retrieval → noul > 0.3: answer from KB
  noul ≤ 0.3: web search → post-web gate:
    1. sufficiency — is there supporting text? (noul)
    2. provenance — does the evidence match the source the question names?
    → both pass: answer from web
    → either fails: abstain

The provenance check is cheap: the question names Bishop/Goodfellow/Geron,
and evidence is tagged by source. Web evidence is never from those sources,
so for book-specific questions the system abstains.

Run: .venv/Scripts/python.exe evaluation/suite/post_web_gate.py
"""
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
THRESHOLD = 0.3

# Books that questions can name
BOOK_SOURCES = {
    "bishop": "book1",
    "goodfellow": "book2",
    "geron": "book3",
    "prml": "book1",
    "deep learning": "book2",
    "hands-on": "book3",
    "hands on": "book3",
}


def named_source(question: str) -> str | None:
    """Extract which book the question names, if any."""
    q = question.lower()
    for name, book in BOOK_SOURCES.items():
        if name in q:
            return book
    return None


def main() -> None:
    from jev_adapter import JevClient

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient()
        return local.c

    questions = {
        "answerable": {
            "type": "noul",
            "instructions": (
                "Can this question be answered using ONLY the supplied evidence? "
                "A definite answer must exist, including a definite yes/no or a "
                "genuine negative."
            ),
            "criteria": {
                "true": "A definite answer can be produced from this evidence.",
                "false": "No definite answer exists in this evidence.",
            },
        }
    }

    from graph import hybrid_retriever

    # Load test cases: topical traps + random absent + books_v2 questions that name a source
    traps = json.load(open(RESULTS / "topical_traps_verified.json", encoding="utf-8"))
    verified_traps = [t for t in traps if t["genuinely_absent"]]

    probes = json.load(open(RESULTS / "unanswerable_probes_v3.json", encoding="utf-8"))
    absent = [p for p in probes if p["likely_absent"]]

    ds = json.load(open(ROOT / "evaluation" / "datasets" / "books_v2.json", encoding="utf-8"))
    # Questions that name a source
    source_questions = []
    for c in ds["questions"]:
        if c.get("answerability") == "answerable" and named_source(c["question"]):
            source_questions.append(c)

    # Build test set
    test_cases = []
    for t in verified_traps:
        test_cases.append({"id": t["id"], "question": t["question"], "type": "topical_trap"})
    for p in absent:
        test_cases.append({"id": p["id"], "question": p["question"], "type": "random_absent"})
    for c in source_questions[:10]:  # sample 10
        test_cases.append({"id": c["id"], "question": c["question"], "type": "books_v2_source"})

    print(f"Post-web gate test: {len(test_cases)} cases")
    print(f"  topical traps: {len(verified_traps)}")
    print(f"  random absent: {len(absent)}")
    print(f"  books_v2 (source named): {len(source_questions[:10])}")
    print()

    def work(case):
        cid, question, ctype = case["id"], case["question"], case["type"]
        # Run web search
        docs = hybrid_retriever.hybrid_search(question, k=12)[:12]
        ctx = "\n\n".join(d.page_content for d in docs)
        state = f"Question: {question}\n\nWeb evidence:\n{ctx}"

        # Sufficiency check (noul)
        try:
            r = client().call(state=state, questions=questions)
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            noul = raw.get("answerable", {}).get("noul")
        except Exception:
            noul = None

        # Provenance check
        source = named_source(question)
        # Web evidence is never from the named source
        provenance_match = source is None  # no source named → provenance N/A

        # Decision
        sufficient = (noul or 0) > THRESHOLD
        if source is None:
            # No source named: sufficiency only
            decision = "ANSWER" if sufficient else "ABSTAIN"
        else:
            # Source named: provenance must match (web never matches)
            decision = "ABSTAIN"  # web evidence never from named source

        return {
            "case_id": cid,
            "type": ctype,
            "question": question,
            "named_source": source,
            "noul": noul,
            "sufficient": sufficient,
            "provenance_match": provenance_match,
            "decision": decision,
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, test_cases))

    # Report
    print("=" * 78)
    print("POST-WEB GATE RESULTS")
    print("=" * 78)

    for ctype in ("topical_trap", "random_absent", "books_v2_source"):
        group = [r for r in rows if r["type"] == ctype]
        if not group:
            continue
        answers = [r for r in group if r["decision"] == "ANSWER"]
        abstains = [r for r in group if r["decision"] == "ABSTAIN"]
        print(f"\n  {ctype} ({len(group)} cases):")
        print(f"    ANSWER: {len(answers)}  ABSTAIN: {len(abstains)}")
        for r in group:
            flag = ""
            if ctype == "books_v2_source" and r["decision"] == "ANSWER":
                flag = "  <-- PROVENANCE FAILURE"
            print(f"      {r['case_id']}  noul={r['noul']:.3f}  source={r['named_source']}  {r['decision']}{flag}")

    # Summary
    total = len(rows)
    answers = [r for r in rows if r["decision"] == "ANSWER"]
    abstains = [r for r in rows if r["decision"] == "ABSTAIN"]
    print(f"\n  TOTAL: {total} cases, {len(answers)} answer, {len(abstains)} abstain")

    # Safety analysis
    print()
    print("  SAFETY ANALYSIS:")
    print(f"    Topical traps (no source): {len([r for r in rows if r['type']=='topical_trap' and r['decision']=='ANSWER'])} answer, {len([r for r in rows if r['type']=='topical_trap' and r['decision']=='ABSTAIN'])} abstain")
    print(f"    Random absent (no source): {len([r for r in rows if r['type']=='random_absent' and r['decision']=='ANSWER'])} answer, {len([r for r in rows if r['type']=='random_absent' and r['decision']=='ABSTAIN'])} abstain")
    print(f"    books_v2 (source named): {len([r for r in rows if r['type']=='books_v2_source' and r['decision']=='ANSWER'])} answer, {len([r for r in rows if r['type']=='books_v2_source' and r['decision']=='ABSTAIN'])} abstain")

    out = RESULTS / "post_web_gate_2026-10-07.json"
    out.write_text(json.dumps({
        "threshold": THRESHOLD,
        "n_cases": total,
        "n_answer": len(answers),
        "n_abstain": len(abstains),
        "rows": rows,
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
