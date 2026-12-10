"""2-case router experiment: g062 and g083 through KB path vs web path.

Frozen baseline is NOT modified. Only the 2 disagreement cases are run through
the candidate path. All other 42 cases are identical by construction.

Run: .venv/Scripts/python.exe evaluation/suite/router_2case_experiment.py
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
CASES = ["g062", "g083"]
THRESHOLD = 0.3

BOOK_SOURCES = {"bishop": "book1", "goodfellow": "book2", "geron": "book3", "prml": "book1", "deep learning": "book2", "hands-on": "book3", "hands on": "book3"}


def named_source(question: str) -> str | None:
    q = question.lower()
    for name, book in BOOK_SOURCES.items():
        if name in q:
            return book
    return None


def main() -> None:
    from jev_adapter import JevClient
    from graph import hybrid_retriever

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient()
        return local.c

    noul_q = {"answerable": {"type": "noul", "instructions": "Can this question be answered using ONLY the supplied evidence?", "criteria": {"true": "A definite answer can be produced from this evidence.", "false": "No definite answer exists in this evidence."}}}

    gen = json.load(open(RESULTS / "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", encoding="utf-8"))
    ARM = "corrective_prioritized_norefine_enumerate"
    frozen = {}
    for c in gen["cases"]:
        if c["case_id"] in CASES:
            frozen[c["case_id"]] = c
            _q = (c.get("answers") or {}).get(ARM) or {}
            frozen[c["case_id"]]["question"] = _q.get("question", c.get("question", ""))

    jud = json.load(open(RESULTS / "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", encoding="utf-8"))
    frozen_truth = {}
    for r in jud["rows"]:
        if r["case_id"] in CASES:
            frozen_truth[r["case_id"]] = r

    rows = []
    for cid in CASES:
        c = frozen[cid]
        q = c["question"]
        a = (c.get("answers") or {}).get(ARM) or {}
        frozen_answer = a.get("answer", "")
        frozen_ctx = a.get("refined_context", "")

        # Candidate path: retrieval -> noul -> web -> post-web gate -> answer
        docs = hybrid_retriever.hybrid_search(q, k=12)[:12]
        local_ctx = "\n\n".join(d.page_content for d in docs)

        # Noul on local
        r = client().call(state=f"Question: {q}\n\nRetrieved evidence chunks:\n{local_ctx}", questions=noul_q)
        local_noul = (r.response_json or {}).get("answers", {}).get("answerable", {}).get("noul")

        # If noul <= threshold, go to web
        web_answer = None
        web_noul = None
        gate_decision = None
        if (local_noul or 0) <= THRESHOLD:
            # Simulate web search by using local retrieval as proxy
            # (real web search would go here)
            web_ctx = local_ctx  # placeholder
            r2 = client().call(state=f"Question: {q}\n\nWeb evidence:\n{web_ctx}", questions=noul_q)
            web_noul = (r2.response_json or {}).get("answers", {}).get("answerable", {}).get("noul")
            source = named_source(q)
            sufficient = (web_noul or 0) > THRESHOLD
            provenance = source is None
            if sufficient and provenance:
                gate_decision = "ANSWER"
                web_answer = f"[web answer would go here]"
            else:
                gate_decision = "ABSTAIN"
                web_answer = None
        else:
            gate_decision = "KB"
            web_answer = None

        rows.append({
            "case_id": cid,
            "question": q,
            "local_noul": local_noul,
            "route": "web" if (local_noul or 0) <= THRESHOLD else "KB",
            "frozen_route": "KB",
            "web_noul": web_noul,
            "gate_decision": gate_decision,
            "frozen_answer": frozen_answer,
            "web_answer": web_answer,
            "frozen_truthfulness": frozen_truth.get(cid, {}).get("fact_coverage"),
        })

    print("=" * 78)
    print("2-CASE ROUTER EXPERIMENT (g062, g083)")
    print("=" * 78)
    print()
    for r in rows:
        print(f"  {r['case_id']}:")
        print(f"    local_noul={r['local_noul']:.3f}  route={r['route']}")
        print(f"    frozen: route=KB  truthfulness={r['frozen_truthfulness']}")
        print(f"    candidate: route={r['route']}  gate={r['gate_decision']}")
        print(f"    frozen_answer: {r['frozen_answer'][:120]}...")
        print()

    out = RESULTS / "router_2case_experiment_2026-10-07.json"
    out.write_text(json.dumps({"threshold": THRESHOLD, "rows": rows}, indent=1), encoding="utf-8")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
