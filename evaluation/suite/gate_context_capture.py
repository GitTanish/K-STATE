"""Retrieve context for all 50 cases WITHOUT generating, then evaluate gate rules.

Fixes the data gap that invalidated the first redesign attempt: the benchmark
artifacts record context_chars=0 for gate-refused cases, so the lexical floor was
scored against empty strings and appeared to separate the classes perfectly.

The production gate evaluator already retrieves (`hybrid_search(question, k=10)`)
and then discards the docs. This persists them, so every candidate gate rule can
be scored offline against REAL contexts at zero generation cost.

Retrieval is local (CPU embeddings) so this makes no provider calls at all.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))
from evidence_gate import content_tokens  # noqa: E402

R = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
TOP_K = 10


def lexical_coverage(question: str, context: str) -> float:
    wanted = content_tokens(question)
    if not wanted:
        return 0.0
    return len(wanted & content_tokens(context)) / len(wanted)


def capture() -> dict[str, Any]:
    from graph import hybrid_retriever

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    captured: dict[str, Any] = {}
    for question in dataset["questions"]:
        docs = hybrid_retriever.hybrid_search(question["question"], k=TOP_K)[:TOP_K]
        captured[question["id"]] = {
            "question": question["question"],
            "answerability": question["answerability"],
            "n_docs": len(docs),
            "context": "\n\n".join(str(d.page_content) for d in docs),
        }
    return captured


def main() -> None:
    out_path = R / "gate_contexts_k10_2026-09-26.json"
    if out_path.exists():
        captured = json.loads(out_path.read_text(encoding="utf-8"))["cases"]
        print(f"reusing {len(captured)} captured contexts from {out_path.name}")
    else:
        print(f"retrieving context for all cases at k={TOP_K} (no generation, no API calls)")
        captured = capture()
        out_path.write_text(json.dumps({
            "source": "graph.hybrid_retriever.hybrid_search, identical to evaluate_production_gate.py",
            "top_k": TOP_K,
            "cost": "zero - local retrieval only",
            "cases": captured,
        }, indent=2), encoding="utf-8")
        print(f"wrote {out_path.name}")

    unans = {k: v for k, v in captured.items() if v["answerability"] == "unanswerable"}
    ans = {k: v for k, v in captured.items() if v["answerability"] == "answerable"}
    for row in captured.values():
        row["lex"] = round(lexical_coverage(row["question"], row["context"]), 4)

    print("\nSANITY: every case now has real context")
    empties = [k for k, v in captured.items() if not v["context"].strip()]
    print(f"  cases with empty context: {len(empties)} {empties}")

    print("\nlexical coverage of the question in the retrieved context:")
    for label, group in (("unanswerable", unans), ("answerable", ans)):
        vals = sorted(v["lex"] for v in group.values())
        print(f"  {label:13} n={len(vals):2} min={vals[0]:.3f} p25={vals[len(vals)//4]:.3f} "
              f"median={vals[len(vals)//2]:.3f} max={vals[-1]:.3f}")
        for cid in sorted(group, key=lambda c: group[c]["lex"])[:6]:
            print(f"      {cid} {group[cid]['lex']:.3f}  {group[cid]['question'][:74]}")

    print(f"\n{'rule':34} {'abstains':>9} {'false abst':>12} {'both':>5}")
    results = []
    for floor in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        ta = sum(1 for v in unans.values() if v["lex"] < floor)
        fa = sum(1 for v in ans.values() if v["lex"] < floor)
        ok = ta == len(unans) and fa == 0
        results.append({"floor": floor, "abstain": ta, "false_abstain": fa, "passes": ok})
        print(f"{'lexical floor ' + str(floor):34} {f'{ta}/{len(unans)}':>9} "
              f"{f'{fa}/{len(ans)}':>12} {'YES' if ok else 'no':>5}")

    (R / "gate_lexical_floor_2026-09-26.json").write_text(json.dumps({
        "cost": "zero - offline on captured contexts",
        "results": results,
        "cases": captured,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
