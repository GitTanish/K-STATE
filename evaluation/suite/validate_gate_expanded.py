"""Validate the Jev answerability gate beyond the 6 negative probes.

Runs the gate's own probe questions (SUFFICIENT / CONTRADICTED / UNKNOWN /
INSUFFICIENT / IRRELEVANT + answerable YES/NO) over:
  - the 44 answerable books_v2 cases (real retrieved context)
  - the 6 existing unanswerable probes (g077-g082)
  - 6 newly authored unanswerable probes, verified absent from the corpus

Reports the false-abstention rate on answerable cases and the refusal rate on
unanswerable cases, which are the two numbers that decide whether the gate can
be wired.

Run: .venv/Scripts/python.exe evaluation/suite/validate_gate_expanded.py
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
    from jev_answerability_benchmark import build_probe_questions, format_probe_state

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient()
        return local.c

    questions = build_probe_questions(include_reason=False)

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
        state = format_probe_state(type("P", (), {"question": q, "evidence": [ctx]})())
        try:
            r = client().call(state=state, questions=questions)
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            def pick(k):
                v = raw.get(k)
                return v.get("choice") if isinstance(v, dict) else v
            return cid, ans, pick("classification"), pick("answerable")
        except Exception as e:
            return cid, ans, f"ERR:{type(e).__name__}", None

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(work, jobs))

    ans_rows = [r for r in rows if r[1] == "answerable"]
    una_rows = [r for r in rows if r[1] == "unanswerable"]

    def rate(group, want):
        ok = [r for r in group if r[2] == want]
        return len(ok), len(group)

    print("=" * 78)
    print("GATE VALIDATION ON AN EXPANDED SET")
    print("=" * 78)
    print(f"  answerable cases : {len(ans_rows)}")
    print(f"  unanswerable cases: {len(una_rows)} (6 existing + {len(NEW_PROBES)} new)")
    print()

    n, t = rate(ans_rows, "SUFFICIENT")
    print(f"  answerable -> SUFFICIENT (correct)   {n}/{t} = {n/t:.1%}")
    n, t = rate(ans_rows, "INSUFFICIENT")
    print(f"  answerable -> INSUFFICIENT (false abstain) {n}/{t} = {n/t:.1%}")
    n, t = rate(ans_rows, "UNKNOWN")
    print(f"  answerable -> UNKNOWN (false abstain)      {n}/{t} = {n/t:.1%}")
    n, t = rate(ans_rows, "IRRELEVANT")
    print(f"  answerable -> IRRELEVANT (false abstain)    {n}/{t} = {n/t:.1%}")
    n, t = rate(ans_rows, "CONTRADICTED")
    print(f"  answerable -> CONTRADICTED (false abstain)  {n}/{t} = {n/t:.1%}")
    errs = [r for r in ans_rows if str(r[2]).startswith("ERR")]
    if errs:
        print(f"  errors: {len(errs)}")
    print()
    n, t = rate(una_rows, "INSUFFICIENT")
    print(f"  unanswerable -> INSUFFICIENT (correct refusal) {n}/{t} = {n/t:.1%}")
    n, t = rate(una_rows, "UNKNOWN")
    print(f"  unanswerable -> UNKNOWN (correct refusal)      {n}/{t} = {n/t:.1%}")
    n, t = rate(una_rows, "SUFFICIENT")
    print(f"  unanswerable -> SUFFICIENT (false accept)       {n}/{t} = {n/t:.1%}")
    n, t = rate(una_rows, "IRRELEVANT")
    print(f"  unanswerable -> IRRELEVANT (false accept)       {n}/{t} = {n/t:.1%}")
    n, t = rate(una_rows, "CONTRADICTED")
    print(f"  unanswerable -> CONTRADICTED (correct refusal)  {n}/{t} = {n/t:.1%}")

    print()
    print("  per-case detail (answerable):")
    for cid, ans, cls, ab in sorted(ans_rows, key=lambda r: r[0]):
        flag = "" if cls == "SUFFICIENT" else "  <-- FALSE ABSTAIN"
        print(f"    {cid}  {str(cls):14} answerable={ab}{flag}")

    print()
    print("  per-case detail (unanswerable):")
    for cid, ans, cls, ab in sorted(una_rows, key=lambda r: r[0]):
        flag = "" if cls in ("INSUFFICIENT", "UNKNOWN", "CONTRADICTED") else "  <-- FALSE ACCEPT"
        print(f"    {cid}  {str(cls):14}{flag}")

    out = RESULTS / "gate_validation_expanded_2026-10-07.json"
    out.write_text(json.dumps({
        "n_answerable": len(ans_rows), "n_unanswerable": len(una_rows),
        "new_probes": [u for u, _ in NEW_PROBES],
        "rows": [{"case_id": c, "answerability": a, "classification": cl, "answerable": ab}
                 for c, a, cl, ab in rows],
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
