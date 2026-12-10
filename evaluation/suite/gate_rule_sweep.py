"""Offline sweep of the abstention rule ladder - zero API cost.

F2's ladder abstains on G9a whenever the grader's own `answerable` flag is False,
regardless of how many required facts it found supported. That produced 5 of the 7
false abstains, including cases at coverage 0.33 and 0.67 where the grader
simultaneously claimed the evidence was absent AND supported part of it. That is
an internal contradiction, and resolving it costs nothing.

All decisions are already on disk, so candidate rules are scored offline against
the dataset's answerability labels. No judge calls, no generation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

R = Path(__file__).resolve().parents[2] / "evaluation" / "results"
GATE = R / "production_gate_evaluation_2026-09-26.json"

# rules that fired, and whether they are coverage-conditional
COVERAGE_CONDITIONAL = {"G0", "G3", "G4", "G5"}


def load() -> list[dict[str, Any]]:
    rows = []
    for row in json.loads(GATE.read_text(encoding="utf-8"))["rows"]:
        rows.append({
            "case_id": row["case_id"],
            "answerability": row["answerability"],
            "rule": row.get("rule"),
            "coverage": float(row.get("coverage") or 0.0),
            "classification": row.get("classification"),
            "answerable": row.get("answerable"),
        })
    return rows


def applies(row: dict[str, Any], *, g9a_needs_zero: bool, g11_needs_zero: bool,
            g8_needs_zero: bool, g9a_disabled: bool = False) -> bool:
    """Would this row abstain under the candidate rule set?

    Mirrors the ladder in evidence_gate.decide(). G8/G11/G9a are the three
    rules that fired on answerable cases; the only lever is whether each also
    requires zero measured support.
    """
    rule = row["rule"]
    cov = row["coverage"]
    if rule in COVERAGE_CONDITIONAL:
        return False  # G0/G3/G4 are PASS rules; G5 already requires coverage == 0
    if rule == "G5":
        return cov == 0.0
    if rule == "G8":
        return True if not g8_needs_zero else cov == 0.0
    if rule == "G9a":
        if g9a_disabled:
            return False
        return True if not g9a_needs_zero else cov == 0.0
    if rule == "G11":
        return True if not g11_needs_zero else cov == 0.0
    return rule == "G_ERR"


def score(rows, **kw) -> dict[str, Any]:
    unans = [r for r in rows if r["answerability"] == "unanswerable"]
    ans = [r for r in rows if r["answerability"] == "answerable"]
    ta = [r["case_id"] for r in unans if applies(r, **kw)]
    fa = [r["case_id"] for r in ans if applies(r, **kw)]
    return {
        "true_abstains": f"{len(ta)}/{len(unans)}",
        "false_abstains": f"{len(fa)}/{len(ans)}",
        "false_ids": fa,
        "missed_ids": [r["case_id"] for r in unans if r["case_id"] not in ta],
        "passes": len(ta) == len(unans) and not fa,
    }


def main() -> None:
    rows = load()
    print("GATE LADDER SWEEP, OFFLINE ON SAVED DECISIONS (zero API cost)\n")
    print(f"{'candidate rule':52} {'true':>6} {'false':>7} {'both':>5}")
    cands = [
        ("F2 as shipped (G8/G9a/G11 unconditional)", dict(g9a_needs_zero=False, g11_needs_zero=False, g8_needs_zero=False)),
        ("G9a requires coverage == 0", dict(g9a_needs_zero=True, g11_needs_zero=False, g8_needs_zero=False)),
        ("G11 requires coverage == 0", dict(g9a_needs_zero=False, g11_needs_zero=True, g8_needs_zero=False)),
        ("G8 requires coverage == 0", dict(g9a_needs_zero=False, g11_needs_zero=False, g8_needs_zero=True)),
        ("G9a + G11 require coverage == 0", dict(g9a_needs_zero=True, g11_needs_zero=True, g8_needs_zero=False)),
        ("G9a + G11 + G8 require coverage == 0", dict(g9a_needs_zero=True, g11_needs_zero=True, g8_needs_zero=True)),
        ("G9a DISABLED (abstain only on absence-assertion)", dict(g9a_needs_zero=False, g11_needs_zero=False, g8_needs_zero=False, g9a_disabled=True)),
    ]
    results = {}
    for label, kw in cands:
        s = score(rows, **kw)
        results[label] = s
        print(f"{label:52} {s['true_abstains']:>6} {s['false_abstains']:>7} "
              f"{'YES' if s['passes'] else 'no':>5}")
        if s["false_ids"] or s["missed_ids"]:
            print(f"{'':52} false={s['false_ids']} missed={s['missed_ids']}")

    best = [k for k, v in results.items() if v["passes"]]
    print(f"\nrules passing both invariants: {len(best)}")
    if best:
        for b in best:
            print(f"  {b}")

    out = {
        "cost": "zero - offline on production_gate_evaluation_2026-09-26.json",
        "lever": "make the three rules that fired on answerable cases require "
                 "zero measured support, so a grader that says 'not answerable' "
                 "while supporting some required facts cannot abstain",
        "results": results,
    }
    (R / "gate_rule_sweep_2026-09-26.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {(R / 'gate_rule_sweep_2026-09-26.json').name}")


if __name__ == "__main__":
    main()
