"""Jev-based eval_each_doc: per-chunk choice scoring with distractor rules.

Redesigned from the investigation findings:
- Per-chunk scoring (not holistic sufficiency)
- Distractor rules in criteria (named entities without answers, wrong method)
- Same blended formula: 0.65 max + 0.35 top-3
- Same routing thresholds: >0.7 GENERATE, 0.1-0.7 AMBIGUOUS, <0.1 INCORRECT

Then compares against the noul router on all 44 answerable cases.

Run: .venv/Scripts/python.exe evaluation/suite/jev_doc_grader.py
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
THRESHOLD = 0.3

# Choice criteria mirror the LLM eval_each_doc score bands
CHUNK_CRITERIA = {
    "DIRECT": "Contains facts or derivations that directly answer the question.",
    "PARTIAL": "Same topic and clearly useful, but incomplete - answers only part.",
    "TANGENTIAL": "Shares vocabulary or named entities with the question but would NOT change the answer.",
    "IRRELEVANT": "Unrelated subject, boilerplate, headers, or padding.",
}
CHOICE_TO_SCORE = {"IRRELEVANT": 0.05, "TANGENTIAL": 0.30, "PARTIAL": 0.65, "DIRECT": 0.95}


def build_state(question: str, chunks: list) -> str:
    parts = [f"Question: {question}\n", "Retrieved evidence chunks:"]
    for i, c in enumerate(chunks):
        parts.append(f"--- CHUNK INDEX {i} ---\n{c}")
    return "\n".join(parts)


def build_questions(n_chunks: int) -> dict:
    questions = {}
    for i in range(n_chunks):
        questions[f"chunk_{i}"] = {
            "type": "choice",
            "instructions": (
                f"How relevant is chunk index {i} to answering the question? "
                "Judge this chunk ALONE. Other chunks must not affect this judgment."
            ),
            "criteria": CHUNK_CRITERIA,
        }
    return questions


def main() -> None:
    from jev_adapter import JevClient
    from graph import hybrid_retriever

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient(model="jev-1.13.0")
        return local.c

    noul_questions = {
        "answerable": {
            "type": "noul",
            "instructions": (
                "Can this question be answered using ONLY the supplied evidence? "
                "A definite answer must exist, including a definite yes/no or a genuine negative."
            ),
            "criteria": {
                "true": "A definite answer can be produced from this evidence.",
                "false": "No definite answer exists in this evidence.",
            },
        }
    }

    ds = json.load(open(ROOT / "evaluation" / "datasets" / "books_v2.json", encoding="utf-8"))
    cases = [c for c in ds["questions"] if c.get("answerability") == "answerable"]

    print(f"Jev doc grader + noul router on {len(cases)} answerable cases\n")

    def work(case):
        cid = case.get("id", case.get("case_id", ""))
        q = case["question"]
        docs = hybrid_retriever.hybrid_search(q, k=12)[:12]

        budgeted, spent = [], 0
        for d in docs:
            L = len(d.page_content)
            if budgeted and spent + L > 22000:
                break
            budgeted.append(d)
            spent += L

        # Jev doc grading: per-chunk choice
        state = build_state(q, [d.page_content for d in budgeted])
        questions = build_questions(len(budgeted))
        try:
            r = client().call(state=state, questions=questions)
            answers = (r.response_json or {}).get("answers", {}) if r.ok else {}
            scores = []
            for i in range(len(budgeted)):
                a = answers.get(f"chunk_{i}", {})
                choice = a.get("choice") if isinstance(a, dict) else None
                scores.append(CHOICE_TO_SCORE.get(choice, 0.0))
        except Exception:
            scores = [0.0] * len(budgeted)

        max_s = max(scores) if scores else 0.0
        top_k = sorted(scores, reverse=True)[:3]
        blended = 0.65 * max_s + 0.35 * (sum(top_k) / len(top_k) if top_k else 0.0)

        if blended > 0.7:
            ev = "GENERATE"
        elif blended > 0.1 or max_s > 0.3:
            ev = "AMBIGUOUS"
        else:
            ev = "INCORRECT"

        # Noul router
        ctx = "\n\n".join(d.page_content for d in docs)
        try:
            r2 = client().call(state=f"Question: {q}\n\nRetrieved evidence chunks:\n{ctx}", questions=noul_questions)
            noul = (r2.response_json or {}).get("answers", {}).get("answerable", {}).get("noul")
        except Exception:
            noul = None

        noul_kb = (noul or 0) > THRESHOLD
        eval_kb = ev in ("GENERATE", "AMBIGUOUS")
        if eval_kb and noul_kb:
            ag = "agree_kb"
        elif not eval_kb and not noul_kb:
            ag = "agree_web"
        elif eval_kb and not noul_kb:
            ag = "disagree_kb_to_web"
        else:
            ag = "disagree_web_to_kb"

        return {
            "case_id": cid,
            "category": case.get("category", ""),
            "blended": round(blended, 4),
            "eval_verdict": ev,
            "noul": noul,
            "agreement": ag,
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, cases))

    agree_kb = [r for r in rows if r["agreement"] == "agree_kb"]
    agree_web = [r for r in rows if r["agreement"] == "agree_web"]
    kb_to_web = [r for r in rows if r["agreement"] == "disagree_kb_to_web"]
    web_to_kb = [r for r in rows if r["agreement"] == "disagree_web_to_kb"]
    total = len(rows)
    agreements = len(agree_kb) + len(agree_web)

    print("=" * 78)
    print("ROUTING CONFUSION MATRIX: Jev doc grader vs Jev noul")
    print("=" * 78)
    print(f"  agree KB:    {len(agree_kb)}")
    print(f"  agree WEB:   {len(agree_web)}")
    print(f"  KB-to-WEB:   {len(kb_to_web)}")
    print(f"  WEB-to-KB:   {len(web_to_kb)}")
    print(f"  agreement:   {agreements}/{total} = {agreements/total:.1%}")

    if kb_to_web:
        print(f"\n  KB->WEB disagreements:")
        for r in kb_to_web:
            n = r['noul'] if r['noul'] is not None else -1
            print(f"    {r['case_id']}  blended={r['blended']:.3f}  noul={n:.3f}  [{r['category']}]")
    if web_to_kb:
        print(f"\n  WEB->KB disagreements:")
        for r in web_to_kb:
            n = r['noul'] if r['noul'] is not None else -1
            print(f"    {r['case_id']}  blended={r['blended']:.3f}  noul={n:.3f}  [{r['category']}]")

    out = RESULTS / "jev_doc_grader_2026-10-07.json"
    out.write_text(json.dumps({
        "n_cases": total,
        "agreement_rate": round(agreements / total, 4),
        "rows": rows,
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
