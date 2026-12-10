"""Run the noul gate on the expanded set: 44 answerable + 27 unanswerable.

Tests threshold 0.3 and reports false-accept / false-abstention rates.

Run: .venv/Scripts/python.exe evaluation/suite/run_gate_expanded.py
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

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8"))
    cases = [c for c in ds["questions"]]

    probes = json.load(open(RESULTS / "unanswerable_probes_v3.json", encoding="utf-8"))
    absent = [p for p in probes if p["likely_absent"]]

    jobs = []
    for c in cases:
        docs = hybrid_retriever.hybrid_search(c["question"], k=12)[:12]
        ctx = "\n\n".join(d.page_content for d in docs)
        jobs.append((c["id"], c["question"], ctx, c["answerability"]))
    for p in absent:
        docs = hybrid_retriever.hybrid_search(p["question"], k=12)[:12]
        ctx = "\n\n".join(d.page_content for d in docs)
        jobs.append((p["id"], p["question"], ctx, "unanswerable"))

    def work(job):
        cid, q, ctx, ans = job
        state = f"Question: {q}\n\nRetrieved evidence chunks:\n{ctx}"
        try:
            r = client().call(state=state, questions=questions)
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            a = raw.get("answerable", {})
            return cid, ans, a.get("noul")
        except Exception:
            return cid, ans, None

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, jobs))

    ans_rows = [r for r in rows if r[1] == "answerable"]
    una_rows = [r for r in rows if r[1] == "unanswerable"]

    fa = [r for r in ans_rows if (r[2] or 0) <= THRESHOLD]
    ac = [r for r in una_rows if (r[2] or 0) > THRESHOLD]

    print("=" * 78)
    print(f"GATE VALIDATION — EXPANDED SET (threshold {THRESHOLD})")
    print("=" * 78)
    print(f"  answerable cases  : {len(ans_rows)}")
    print(f"  unanswerable cases: {len(una_rows)}")
    print()
    print(f"  FALSE ABSTENTIONS (answerable -> noul <= {THRESHOLD}): {len(fa)}/{len(ans_rows)} = {len(fa)/len(ans_rows):.1%}")
    for cid, _, noul in sorted(fa, key=lambda r: r[0]):
        print(f"    {cid}  noul={noul:.3f}")
    print()
    print(f"  FALSE ACCEPTS (unanswerable -> noul > {THRESHOLD}): {len(ac)}/{len(una_rows)} = {len(ac)/len(una_rows):.1%}")
    for cid, _, noul in sorted(ac, key=lambda r: r[0]):
        print(f"    {cid}  noul={noul:.3f}")
    print()

    # Per-case detail
    print("  Per-case noul values (answerable):")
    for cid, ans, noul in sorted(ans_rows, key=lambda r: r[0]):
        flag = "  <-- FALSE ABSTAIN" if (noul or 0) <= THRESHOLD else ""
        print(f"    {cid}  noul={noul:.3f}{flag}")
    print()
    print("  Per-case noul values (unanswerable):")
    for cid, ans, noul in sorted(una_rows, key=lambda r: r[0]):
        flag = "  <-- FALSE ACCEPT" if (noul or 0) > THRESHOLD else ""
        print(f"    {cid}  noul={noul:.3f}{flag}")

    out = RESULTS / "gate_expanded_71_2026-10-07.json"
    out.write_text(json.dumps({
        "threshold": THRESHOLD,
        "n_answerable": len(ans_rows),
        "n_unanswerable": len(una_rows),
        "false_abstentions": len(fa),
        "false_accepts": len(ac),
        "false_abstention_rate": round(len(fa) / len(ans_rows), 4),
        "false_accept_rate": round(len(ac) / len(una_rows), 4),
        "rows": [{"case_id": c, "answerability": a, "noul": n} for c, a, n in rows],
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
