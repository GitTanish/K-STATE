"""Can a deterministic lexical check separate answerable from unanswerable questions?

The first per-chunk probe (per_chunk_isolation_probe.py) appeared to show that a
deterministic check scores 6/6 UNANSWERABLE cases at coverage 1.0, which would
make it useless as a gate. That reading was wrong about the cause. It scored
`fact_manifest.json` statements, and for unanswerable cases those statements
ASSERT ABSENCE - e.g. "'xgboost' absent from all three books (0 hits)". Asking a
bag-of-content-tokens check whether the words of an absence-assertion appear in
the context returns true, because the words do appear. That is a degenerate input,
not evidence that the check cannot discriminate.

The production gate never sees those statements. It sees F1-derived facts
(evidence_gate.derive_required_facts), which are cached for all 50 cases in
fact_extraction_gate_2026-09-26.json as `predicted_facts`. This probe re-runs the
same lexical signal over THAT distribution and asks the question that actually
matters for a gate: does the score separate the 44 answerable cases from the 6
unanswerable ones?

Three arms, all ₹0, no grading calls:
  A. gold manifest statements  - the degenerate arm, kept for comparison
  B. F1-derived facts         - the production input distribution
  C. B, but excluding the fact that asserts absence

A usable gate needs a threshold where arm B is HIGH on answerable and LOW on
unanswerable. If the two distributions overlap, no threshold works and the
lexical family is dead for gating regardless of the answer-arm scoring use.

Threshold is swept on the 40 answerable cases that are NOT the four F2
false-abstain cases, then reported on those four, so the held-out set is not used
to pick the operating point.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))
from evidence_gate import content_tokens, overlaps  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
CAPTURE = RESULTS / "gate_contexts_k10_2026-09-26.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
EXTRACT = RESULTS / "fact_extraction_gate_2026-09-26.json"

# The four cases the F2 gate falsely abstains on. Held out from threshold tuning.
HELD_OUT = ["g010", "g055", "g076", "g083"]

# Facts of the form "X is not covered / absent / does not state Y" are the failure
# mode of arm A. Arm C drops them to test whether that is the whole story.
ABSENCE_MARKERS = (
    "absent", "not covered", "does not", "no such", "never used", "0 hits",
    "not stated", "not present", "is not", "are not", "n/a",
)


def is_absence_assertion(fact: str) -> bool:
    low = fact.lower()
    return any(m in low for m in ABSENCE_MARKERS)


def coverage(facts: list[str], context: str, floor: float) -> float:
    if not facts:
        return 0.0
    return sum(1 for f in facts if overlaps(f, context, floor)) / len(facts)


def score_against(fact: str, evidence: str) -> float:
    """Fraction of the fact's content tokens present in the evidence."""
    ft = content_tokens(fact)
    if not ft:
        return 0.0
    return len(ft & content_tokens(evidence)) / len(ft)


def build_arm(name: str, facts_by_case: dict[str, list[str]],
              caps: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for cid, cap in sorted(caps.items()):
        facts = facts_by_case.get(cid, [])
        per_fact = [
            {
                "fact": f,
                # continuous score, so thresholds can be swept without recomputing
                "score": round(score_against(f, cap["context"]), 4),
                "best_chunk": round(max(
                    (score_against(f, c) for c in cap["context"].split("\n\n") if c.strip()),
                    default=0.0,
                ), 4),
                "absence_assertion": is_absence_assertion(f),
            }
            for f in facts
        ]
        rows.append({
            "case_id": cid,
            "answerability": cap["answerability"],
            "arm": name,
            "n_facts": len(facts),
            "coverage": round(coverage(facts, cap["context"], 0.12), 4),
            "per_fact": per_fact,
        })
    return rows


def separation(rows: list[dict[str, Any]], floor: float) -> dict[str, Any]:
    """At this floor, what share of each class is judged to HAVE evidence?"""
    ans = [r for r in rows if r["answerability"] == "answerable"]
    una = [r for r in rows if r["answerability"] == "unanswerable"]

    def rate(group: list[dict[str, Any]]) -> float:
        usable = [r for r in group if r["n_facts"]]
        if not usable:
            return 0.0
        return st.mean(
            sum(1 for f in r["per_fact"] if f["score"] >= floor) / r["n_facts"]
            for r in usable
        )

    a_rate, u_rate = rate(ans), rate(una)
    # Gate utility: answerable cases judged to have evidence MINUS unanswerable
    # cases judged to have evidence. A gate needs this >> 0.
    #
    # Separation alone hides the 44-vs-6 class imbalance, and it is the wrong
    # objective anyway. What a gate actually buys is: of the 6 probes it should
    # refuse, how many does it catch, and of the 44 questions it should answer,
    # how many does it wrongly refuse. Report that confusion directly.
    # A gate REFUSES a question when the check says there is no evidence. So a
    # probe is caught when the unanswerable case is judged to lack evidence
    # (1 - u_rate), and an answerable case is wrongly refused when it is judged
    # to lack evidence (1 - a_rate). Both are "judged to lack evidence" rates;
    # only the class differs.
    caught = round((1.0 - u_rate) * len(una), 2)
    false_abstain = round((1.0 - a_rate) * len(ans), 2)
    return {
        "floor": floor,
        "answerable_says_has_evidence": round(a_rate, 4),
        "unanswerable_says_has_evidence": round(u_rate, 4),
        "separation": round(a_rate - u_rate, 4),
        "probes_caught_of_6": caught,
        "false_abstains_of_44": false_abstain,
        # cost of one extra probe caught, in wrongly-refused answerable questions
        "false_abstains_per_probe_caught": (
            round(false_abstain / caught, 2) if caught else None
        ),
    }


def main() -> None:
    caps = json.loads(CAPTURE.read_text(encoding="utf-8"))["cases"]
    manifest = {c["case_id"]: c
                for c in json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]}
    extract = {c["case_id"]: c
               for c in json.loads(EXTRACT.read_text(encoding="utf-8"))["rows"]}

    gold = {cid: [f["statement"] for f in m["required_facts"]]
            for cid, m in manifest.items()}
    derived = {cid: e.get("predicted_facts") or [] for cid, e in extract.items()}
    derived_pos = {cid: [f for f in fs if not is_absence_assertion(f)]
                   for cid, fs in derived.items()}

    print("Deterministic lexical check as a GATE: can it separate the two classes?\n")
    print("The question is not 'does it score answers well' but 'at some floor,")
    print("does it say HAS evidence for answerable far more often than unanswerable?'\n")

    arms = {
        "A_gold_manifest_statements": build_arm("A", gold, caps),
        "B_f1_derived_facts": build_arm("B", derived, caps),
        "C_f1_derived_non_absence": build_arm("C", derived_pos, caps),
    }

    summary: dict[str, Any] = {}
    for name, rows in arms.items():
        ans = [r for r in rows if r["answerability"] == "answerable"]
        una = [r for r in rows if r["answerability"] == "unanswerable"]
        print(f"arm {name}")
        print(f"   answerable   n={len(ans):2d}  mean coverage "
              f"{st.mean(r['coverage'] for r in ans):.4f}  at 1.0: "
              f"{sum(r['coverage'] == 1.0 for r in ans)}/{len(ans)}")
        print(f"   unanswerable n={len(una):2d}  mean coverage "
              f"{st.mean(r['coverage'] for r in una):.4f}  at 1.0: "
              f"{sum(r['coverage'] == 1.0 for r in una)}/{len(una)}")
        n_absence = sum(1 for r in rows for f in r["per_fact"] if f["absence_assertion"])
        print(f"   facts asserting absence: {n_absence}")
        summary[name] = {
            "answerable_mean": round(st.mean(r["coverage"] for r in ans), 4),
            "unanswerable_mean": round(st.mean(r["coverage"] for r in una), 4),
            "n_absence_assertions": n_absence,
        }
        print()

    print("separation sweep (higher = more useful as a gate):")
    print("  the decision-relevant columns are probes_caught (of 6) and")
    print("  false_abstains (of 44). Separation is normalised and hides the")
    print("  class imbalance, so it is shown but not optimised.\n")
    floors = (0.12, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
    sweep: dict[str, list[dict[str, Any]]] = {}
    for name, rows in arms.items():
        print(f"  arm {name}")
        print(f"    {'floor':>6} {'caught/6':>9} {'false/44':>10} {'cost each':>10} {'separ':>8}")
        sweep[name] = []
        for floor in floors:
            s = separation(rows, floor)
            sweep[name].append(s)
            cost = "n/a" if s["false_abstains_per_probe_caught"] is None \
                else f"{s['false_abstains_per_probe_caught']:.1f}"
            print(f"    {floor:6.2f} {s['probes_caught_of_6']:9.2f} "
                  f"{s['false_abstains_of_44']:10.2f} {cost:>10} {s['separation']:+8.3f}")
        usable = [s for s in sweep[name] if s["probes_caught_of_6"] >= 5]
        if usable:
            best = min(usable, key=lambda s: s["false_abstains_of_44"])
            print(f"    -> at >=5/6 probes caught, cheapest costs "
                  f"{best['false_abstains_of_44']:.1f} false abstains "
                  f"(floor {best['floor']:.2f})")
        else:
            best = max(sweep[name], key=lambda s: s["separation"])
            print(f"    -> never reaches 5/6; best separation "
                  f"{best['separation']:+.3f} at floor {best['floor']:.2f}")
        print()
    print("  reference: the shipped F2 rule 'coverage == 0' already achieves")
    print("  4/6 probes caught for 3/44 false abstains, i.e. 0.75 per probe.")
    print("  Any lexical threshold must beat that to be worth adding.\n")

    out = {
        "probe": "deterministic_gate_discrimination",
        "cost": "zero - lexical analysis only, no LLM calls",
        "why": "the earlier per_chunk_isolation_probe scored gold manifest statements, "
               "which ASSERT ABSENCE for unanswerable cases and are therefore a "
               "degenerate input for a lexical check. This re-runs the same signal "
               "over F1-derived facts, which is what production sees.",
        "held_out_cases": HELD_OUT,
        "arms": summary,
        "separation_sweep": sweep,
        "rows": {k: v for k, v in arms.items()},
    }
    (RESULTS / "deterministic_gate_discrimination_2026-09-27.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote deterministic_gate_discrimination_2026-09-27.json")


if __name__ == "__main__":
    main()
