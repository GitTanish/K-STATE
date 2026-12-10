"""Test the noul reframing of the Jev answerability gate.

Hypothesis: the 5-way choice (SUFFICIENT/CONTRADICTED/UNKNOWN/INSUFFICIENT/IRRELEVANT)
conflates topical relevance with sufficiency, causing 18.2% false abstention on
answerable cases. A single noul question ("Can this question be answered using ONLY
the supplied evidence?") is simpler, more aligned with Jev's design, and should
reduce false abstention.

Also tests confidence routing: escalate low-confidence cases instead of trusting
the verdict.

Run: .venv/Scripts/python.exe evaluation/suite/test_noul_gate.py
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
NEW_PROBES = [
    ("u004", "Explain the concept of gradient checkpointing in deep learning."),
    ("u006", "How does rotary position embedding (RoPE) work in large language models?"),
    ("u007", "What is the difference between Adam and AdamW optimizers?"),
    ("u009", "What is the purpose of the attention mask in transformer models?"),
    ("u010", "How does the contrastive learning framework SimCLR work?"),
    ("u013", "What is the purpose of layer scaling in deep transformer models?"),
]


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

    jobs = []
    for c in cases:
        docs = hybrid_retriever.hybrid_search(c["question"], k=12)[:12]
        ctx = "\n\n".join(d.page_content for d in docs)
        jobs.append((c["id"], c["question"], ctx, c["answerability"]))
    for uid, q in NEW_PROBES:
        docs = hybrid_retriever.hybrid_search(q, k=12)[:12]
        ctx = "\n\n".join(d.page_content for d in docs)
        jobs.append((uid, q, ctx, "unanswerable"))

    def work(job):
        cid, q, ctx, ans = job
        state = f"Question: {q}\n\nRetrieved evidence chunks:\n{ctx}"
        try:
            r = client().call(state=state, questions=questions)
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            a = raw.get("answerable", {})
            noul = a.get("noul")
            conf = a.get("confidence")
            return cid, ans, noul, conf
        except Exception as e:
            return cid, ans, None, None

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, jobs))

    ans_rows = [r for r in rows if r[1] == "answerable"]
    una_rows = [r for r in rows if r[1] == "unanswerable"]

    def rate(group, pred):
        ok = [r for r in group if pred(r)]
        return len(ok), len(group)

    print("=" * 78)
    print("NOUL GATE REFRAMING — expanded set (44 answerable + 12 unanswerable)")
    print("=" * 78)
    print()

    # Threshold sweep
    print("  Threshold sweep (noul > threshold = answerable):")
    print(f"  {'threshold':>10} {'false_abstain':>14} {'false_accept':>14}")
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        fa, ta = rate(ans_rows, lambda r: (r[2] or 0) <= thr)
        ac, tc = rate(una_rows, lambda r: (r[2] or 0) > thr)
        print(f"  {thr:>10.1f} {fa:>4}/{ta} = {fa/ta:>6.1%} {ac:>4}/{tc} = {ac/tc:>6.1%}")

    # Confidence routing
    print()
    print("  Confidence routing (escalate if confidence < 0.8):")
    for thr in (0.5, 0.6, 0.7):
        for conf_thr in (0.7, 0.8, 0.9):
            def pred(r):
                noul, conf = r[2], r[3]
                if conf is not None and conf < conf_thr:
                    return None  # escalate
                return (noul or 0) > thr
            fa = sum(1 for r in ans_rows if pred(r) is False)
            ac = sum(1 for r in una_rows if pred(r) is True)
            esc = sum(1 for r in rows if pred(r) is None)
            print(f"    noul>{thr:.1f} conf<{conf_thr:.1f}: "
                  f"false_abstain {fa}/{len(ans_rows)} = {fa/len(ans_rows):.1%}  "
                  f"false_accept {ac}/{len(una_rows)} = {ac/len(una_rows):.1%}  "
                  f"escalated {esc}")

    # Best operating point
    print()
    print("  Per-case detail (noul > 0.5):")
    for cid, ans, noul, conf in sorted(ans_rows, key=lambda r: r[0]):
        verdict = "ANSWERABLE" if (noul or 0) > 0.5 else "ABSTAIN"
        flag = "" if verdict == "ANSWERABLE" else "  <-- FALSE ABSTAIN"
        print(f"    {cid}  noul={noul if noul is not None else -1:.3f}  conf={conf if conf is not None else -1:.3f}  {verdict}{flag}")
    print()
    for cid, ans, noul, conf in sorted(una_rows, key=lambda r: r[0]):
        verdict = "ANSWERABLE" if (noul or 0) > 0.5 else "ABSTAIN"
        flag = "" if verdict == "ABSTAIN" else "  <-- FALSE ACCEPT"
        print(f"    {cid}  noul={noul if noul is not None else -1:.3f}  conf={conf if conf is not None else -1:.3f}  {verdict}{flag}")

    out = RESULTS / "gate_noul_reframing_2026-10-07.json"
    out.write_text(json.dumps({
        "n_answerable": len(ans_rows), "n_unanswerable": len(una_rows),
        "new_probes": [u for u, _ in NEW_PROBES],
        "rows": [{"case_id": c, "answerability": a, "noul": n, "confidence": cf}
                 for c, a, n, cf in rows],
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
