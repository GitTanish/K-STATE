"""Measure how often Stage.INTENT classifies a question as `complex` / `temporal`.

Why: `retrieve()` (graph.py:779) spends one LLM call per request on
QueryTypeClassification. The verdict is consumed in exactly two places:
  - graph.py:1148  `query_type == "complex"`  -> decompose_subqueries loop
  - graph.py:924   `query_type == "temporal"` -> web-search time limit "m"
Neither `query_type` nor `query_confidence` is persisted in any run artifact, so the
call's value has never actually been measured. This measures it.

Cost: one small classification per dataset question, through the normal
ModelRouter so the stage cache applies (a re-run is free). NIM free tier,
paced at the configured 30 RPM ceiling.

Run: .venv/Scripts/python.exe evaluation/suite/query_type_usage_probe.py
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("STAGE_INTENT_MODEL", "groq:openai/gpt-oss-20b")

# GROQ_API_KEY4 returns 401. The router rotates only on rate-limit/transient
# errors, so a dead key raises AuthenticationError instead of rotating to a live
# one and every later request fails. Exclude it here so the measurement is clean.
_valid_groq = []
for _line in open(ROOT / ".env", encoding="utf-8"):
    _line = _line.strip()
    if _line.startswith("GROQ_API_KEY="):
        _valid_groq.append(_line.split("=", 1)[1].strip())
    for _suffix in ("2", "3", "5"):  # 4 verified dead
        if _line.startswith("GROQ_API_KEY%s=" % _suffix):
            _valid_groq.append(_line.split("=", 1)[1].strip())
if _valid_groq:
    os.environ["GROQ_API_KEYS"] = ",".join(_valid_groq)
    print("using %d verified-live groq keys (KEY4 excluded: 401)" % len(_valid_groq))


async def main() -> None:
    from graph import query_type_prompt
    from model_router import ModelRouter
    from models import QueryTypeClassification
    from policy import Stage

    ds = json.loads((ROOT / "evaluation/datasets/books_v2.json").read_text(encoding="utf-8"))
    questions = [(q["id"], q["question"], q.get("answerability", "")) for q in ds["questions"]]
    print("dataset questions: %d" % len(questions))

    router = ModelRouter()
    counts: Counter = Counter()
    per_case: list[dict] = []

    for qid, question, answerability in questions:
        try:
            res = await router.ainvoke_prompt(
                Stage.INTENT, query_type_prompt, {"question": question},
                QueryTypeClassification,
            )
            qtype = res.type
            conf = float(getattr(res, "confidence", 0.0))
        except Exception as exc:
            # retrieve() swallows this and defaults to "factual"; do the same here so
            # a provider blip cannot masquerade as a routing decision.
            qtype, conf = "ERROR->factual", 0.0
            print("  %-6s ERROR %s: %s" % (qid, type(exc).__name__, str(exc)[:60]))
        counts[qtype] += 1
        per_case.append({"case_id": qid, "query_type": qtype, "confidence": round(conf, 3),
                         "answerability": answerability, "question": question})

    total = len(per_case)
    print()
    print("=" * 72)
    print("QUERY_TYPE DISTRIBUTION over %d dataset questions" % total)
    print("=" * 72)
    for k, v in counts.most_common():
        print("  %-18s %3d  (%5.1f%%)" % (k, v, 100.0 * v / total))

    complex_n = counts.get("complex", 0)
    temporal_n = counts.get("temporal", 0)
    print()
    print("DECISION IMPACT")
    print("  complex  -> triggers the decompose_subqueries agentic loop : %d/%d (%.1f%%)"
          % (complex_n, total, 100.0 * complex_n / total))
    print("  temporal -> changes the web-search time limit             : %d/%d (%.1f%%)"
          % (temporal_n, total, 100.0 * temporal_n / total))
    print()
    if complex_n == 0:
        print("  >> `complex` never fires. graph.py:1148 is a DEAD BRANCH on this")
        print("     dataset, so the INTENT call buys nothing but cost + latency.")
    elif complex_n / total < 0.10:
        print("  >> `complex` is rare (<10%). Removing the call would drop the branch")
        print("     entirely; confirm that branch has no other value first.")
    else:
        print("  >> `complex` fires often. Replacing the call with a heuristic or")
        print("     running it concurrently is safer than removing it.")

    out = ROOT / "evaluation/results/query_type_usage_probe.json"
    out.write_text(json.dumps({
        "note": "Stage.INTENT classification over the books_v2 question set",
        "model": os.environ["STAGE_INTENT_MODEL"],
        "n": total,
        "distribution": dict(counts),
        "rows": per_case,
    }, indent=1), encoding="utf-8")
    print("\nwrote %s" % out)


if __name__ == "__main__":
    asyncio.run(main())