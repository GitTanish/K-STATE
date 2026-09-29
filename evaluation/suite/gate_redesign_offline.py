"""Offline redesign test for the abstention gate - zero API cost.

F2 failed because the gate abstains on an LLM-inferred coverage-0 signal, which
is rare (retriever omission is only 7.6% of facts) AND non-deterministic, giving
7-9 false abstains among 44 answerable cases.

The redesign is a conjunction: abstain only when the stochastic LLM signal AND a
deterministic lexical signal both say the evidence is absent. The deterministic
half cannot flip between runs, so agreement between two independent signals
should cut false abstains without losing true ones.

The existing gate decisions are already on disk, so every candidate rule is
evaluated offline for free. Ground truth is the dataset's answerability label;
no judge and no generation calls.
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
GATE = R / "production_gate_evaluation_2026-09-26.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
RUN = R / "k10_norefine_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"


def lexical_coverage(question: str, context: str) -> float:
    """Deterministic share of the question's content tokens present in context."""
    wanted = content_tokens(question)
    if not wanted:
        return 0.0
    return len(wanted & content_tokens(context)) / len(wanted)


def main() -> None:
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    manifest = {c["case_id"]: c for c in json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]}
    run = json.loads(RUN.read_text(encoding="utf-8"))
    ctx_by_case = {
        c["case_id"]: "\n\n".join(
            str(c["answers"][ARM].get("context") or "") for _ in [0]
        )
        for c in run["cases"] if ARM in (c.get("answers") or {})
    }

    rows = []
    for row in gate["rows"]:
        cid = row["case_id"]
        question = manifest[cid]["question"]
        # use the question text as the probe; context from the measured run
        ctx = ctx_by_case.get(cid, "")
        rows.append({
            "case_id": cid,
            "answerability": row["answerability"],
            "gate_decision": row["decision"],
            "llm_coverage": row.get("coverage") or 0.0,
            "rule": row.get("rule"),
            "lex": lexical_coverage(question, ctx),
        })

    unans = [r for r in rows if r["answerability"] == "unanswerable"]
    ans = [r for r in rows if r["answerability"] == "answerable"]

    def evaluate(name: str, fn) -> dict[str, Any]:
        ta = sum(1 for r in unans if fn(r))
        fa = sum(1 for r in ans if fn(r))
        return {
            "rule": name,
            "abstain_unanswerable": f"{ta}/{len(unans)}",
            "false_abstain_answerable": f"{fa}/{len(ans)}",
            "passes_both_invariants": ta == len(unans) and fa == 0,
        }

    llm_zero = lambda r: r["gate_decision"] == "ABSTAIN"

    results = [
        evaluate("F2 as shipped (LLM coverage-0 only)", llm_zero),
        evaluate("lexical floor 0.30 only", lambda r: r["lex"] < 0.30),
        evaluate("lexical floor 0.25 only", lambda r: r["lex"] < 0.25),
        evaluate("lexical floor 0.20 only", lambda r: r["lex"] < 0.20),
        evaluate("CONJUNCTION: LLM abstains AND lex<0.30", lambda r: llm_zero(r) and r["lex"] < 0.30),
        evaluate("CONJUNCTION: LLM abstains AND lex<0.25", lambda r: llm_zero(r) and r["lex"] < 0.25),
        evaluate("CONJUNCTION: LLM abstains AND lex<0.20", lambda r: llm_zero(r) and r["lex"] < 0.20),
    ]

    print("GATE REDESIGN, EVALUATED OFFLINE ON EXISTING DECISIONS (no API cost)\n")
    print(f"{'rule':44} {'abstains':>10} {'false abst':>12} {'both':>6}")
    for r in results:
        print(f"{r['rule']:44} {r['abstain_unanswerable']:>10} {r['false_abstain_answerable']:>12} "
              f"{'YES' if r['passes_both_invariants'] else 'no':>6}")

    print("\nlexical coverage by answerability (separation check):")
    for label, group in (("unanswerable", unans), ("answerable", ans)):
        vals = sorted(r["lex"] for r in group)
        print(f"  {label:13} n={len(vals):2} min={vals[0]:.3f} p25={vals[len(vals)//4]:.3f} "
              f"median={vals[len(vals)//2]:.3f} max={vals[-1]:.3f}")

    print("\nper-case detail for cases F2 falsely abstained on:")
    for r in sorted((r for r in ans if llm_zero(r)), key=lambda r: r["lex"]):
        print(f"  {r['case_id']} rule={r['rule']:4} llm_cov={r['llm_coverage']:.2f} lex={r['lex']:.3f}")

    out = {"evaluated": "offline on production_gate_evaluation_2026-09-26.json",
           "cost": "zero - no judge, no generation",
           "results": results,
           "rows": rows}
    (R / "gate_redesign_offline_2026-09-26.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {(R / 'gate_redesign_offline_2026-09-26.json').name}")


if __name__ == "__main__":
    main()
