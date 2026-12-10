"""Cost baseline for the frozen 50-case suite.

The frozen artifact records the FINAL generation call's usage per case. The
harness figures in EVALUATION.md 8.9 are the total including DOC_GRADING, so the
two are different quantities and are reported separately here.

A live run with stage attribution would fill in DOC_GRADING / INTENT /
QUERY_REWRITE, which is only possible once a provider is available.

Run: .venv/Scripts/python.exe evaluation/suite/cost_baseline.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RATES = {  # per 1M tokens, in the provider's own currency
    "aicredits": {"input": 15.12, "output": 60.49, "currency": "INR"},
    "groq": {"input": 0.0, "output": 0.0, "currency": "USD"},
    "nvidia": {"input": 0.0, "output": 0.0, "currency": "USD"},
}
ARTIFACT = ROOT / "evaluation" / "results" / "gen_norefine_enumerate_k20_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"


def main() -> None:
    d = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    rows = []
    for c in d["cases"]:
        a = (c.get("answers") or {}).get(ARM) or {}
        u = a.get("usage") or {}
        rows.append({
            "case_id": c.get("case_id"),
            "answerability": c.get("answerability"),
            "prompt": int(u.get("prompt", 0) or 0),
            "completion": int(u.get("completion", 0) or 0),
            "refused": bool(a.get("refused")),
        })

    answerable = [r for r in rows if r["answerability"] == "answerable"]
    refused = [r for r in rows if r["answerability"] == "unanswerable"]

    def totals(group, provider="aicredits"):
        p = sum(r["prompt"] for r in group)
        c = sum(r["completion"] for r in group)
        rate = RATES[provider]
        cost = p * rate["input"] / 1e6 + c * rate["output"] / 1e6
        return {"prompt": p, "completion": c, "total": p + c, "cost": round(cost, 4),
                "currency": rate["currency"]}

    print("=" * 78)
    print("COST BASELINE — frozen 50-case suite")
    print("=" * 78)
    print(f"  artifact: {ARTIFACT.name}")
    print(f"  arm:      {ARM}")
    print()

    for label, group in [
        ("ALL 50 cases", rows),
        ("44 answerable", answerable),
        ("6 unanswerable (refused, 0 generation calls)", refused),
    ]:
        t = totals(group)
        print(f"  {label}")
        print(f"    prompt     {t['prompt']:>8,}")
        print(f"    completion {t['completion']:>8,}")
        print(f"    cost       {t['cost']:>8} {t['currency']}")

    a = totals(answerable)
    print()
    print(f"  per answerable case: {a['prompt']/len(answerable):.0f} prompt tokens, "
          f"{a['completion']/len(answerable):.0f} completion tokens, "
          f"{a['cost']/len(answerable):.4f} {a['currency']}")

    # The same tokens priced on the free providers, to show the migration headroom
    print()
    print("  Same FINAL-stage tokens, priced per provider:")
    for provider in ("aicredits", "groq", "nvidia"):
        t = totals(rows, provider)
        print(f"    {provider:10} {t['cost']:>8} {t['currency']}")

    out = ROOT / "evaluation" / "results" / "cost_baseline_2026-10-07.json"
    out.write_text(json.dumps({
        "artifact": ARTIFACT.name,
        "arm": ARM,
        "stage_measured": "FINAL only",
        "all_50": totals(rows),
        "answerable_44": a,
        "unanswerable_6": totals(refused),
        "per_answerable": {
            "prompt": round(a["prompt"] / len(answerable), 1),
            "completion": round(a["completion"] / len(answerable), 1),
            "cost": round(a["cost"] / len(answerable), 4),
        },
        "note": (
            "FINAL-stage generation only. DOC_GRADING / INTENT / QUERY_REWRITE are not "
            "in this artifact; EVALUATION.md 8.9 records the harness total (INR 2.97) "
            "which includes them. Stage attribution for those needs a live run."
        ),
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
