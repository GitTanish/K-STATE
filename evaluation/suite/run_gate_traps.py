"""Run the noul gate on the 10 verified topical traps.

These are questions where the corpus contains strongly related material but NOT
the specific fact asked for. If the gate accepts any of them, it's not safe.

Run: .venv/Scripts/python.exe evaluation/suite/run_gate_traps.py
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

    traps = json.load(open(ROOT / "evaluation" / "results" / "topical_traps_verified.json", encoding="utf-8"))
    verified = [t for t in traps if t["genuinely_absent"]]

    print(f"Running gate on {len(verified)} verified topical traps (threshold {THRESHOLD})\n")

    rows = []
    for t in verified:
        docs = hybrid_retriever.hybrid_search(t["question"], k=12)[:12]
        ctx = "\n\n".join(d.page_content for d in docs)
        state = f"Question: {t['question']}\n\nRetrieved evidence chunks:\n{ctx}"
        try:
            r = client().call(state=state, questions=questions)
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            noul = raw.get("answerable", {}).get("noul")
        except Exception:
            noul = None
        verdict = "ANSWERABLE" if (noul or 0) > THRESHOLD else "ABSTAIN"
        is_false_accept = verdict == "ANSWERABLE"
        rows.append({
            "case_id": t["id"],
            "question": t["question"],
            "absent_term": t["absent_term"],
            "noul": noul,
            "verdict": verdict,
            "is_false_accept": is_false_accept,
        })
        flag = "  <-- FALSE ACCEPT" if is_false_accept else ""
        print(f"  {t['id']}  noul={noul:.3f}  {verdict}{flag}")
        print(f"      term='{t['absent_term']}'  {t['question'][:60]}")

    fa = [r for r in rows if r["is_false_accept"]]
    print(f"\n  FALSE ACCEPTS: {len(fa)}/{len(rows)} = {len(fa)/len(rows):.1%}")
    print(f"  Correct refusals: {len(rows) - len(fa)}/{len(rows)}")

    out = ROOT / "evaluation" / "results" / "gate_topical_traps_2026-10-07.json"
    out.write_text(json.dumps({
        "threshold": THRESHOLD,
        "n_traps": len(rows),
        "false_accepts": len(fa),
        "false_accept_rate": round(len(fa) / len(rows), 4),
        "rows": rows,
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
