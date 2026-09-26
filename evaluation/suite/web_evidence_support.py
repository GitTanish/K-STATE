"""Does web evidence actually SUPPORT the missing facts, or is it only topically related?

Zero generation cost. Takes the retained page text from the web recovery probe
and asks the atomic judge, per missing required fact, whether the fetched web
evidence entails the fact. This is the step the lexical-overlap probe cannot
answer: 0.12 token overlap shows a page is *about* the topic, not that it
supports the proposition.

The evidence presented to the judge is the same concatenation of fetched pages
the model would receive, so the verdict is about the real production input.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atomic_fact_judge import (  # noqa: E402
    JUDGE_MODEL, choice_of, client, judge_once, mode_vote,
)

RESULTS = ROOT / "evaluation" / "results"
VERDICTS = ("supported", "not_supported", "contradicted")
# A tie must not manufacture support.
TIE = {"contradicted": 2, "not_supported": 1, "supported": 0}
MAX_EVIDENCE_CHARS = 24000


def build_state(question: str, facts: list[dict[str, Any]], evidence: str) -> str:
    lines = [
        "You are checking whether retrieved web evidence supports specific claims",
        "from a textbook. The evidence below is a concatenation of unrelated web",
        "pages returned by a search engine. Judge only what the evidence states.",
        "",
        f"Question context: {question}",
        "",
        "Claims to check:",
    ]
    for index, fact in enumerate(facts, start=1):
        lines.append(f"{index}. {fact['statement']}")
    lines += ["", "=== RETRIEVED WEB EVIDENCE ===", evidence.strip()]
    return "\n".join(lines)


def build_questions(n_facts: int) -> dict[str, Any]:
    questions: dict[str, Any] = {}
    for index in range(1, n_facts + 1):
        questions[f"fact_{index}"] = {
            "type": "choice",
            "instructions": (
                f"Does the retrieved web evidence support claim {index}? Judge only whether "
                "the evidence itself states or entails the claim. Do not use outside knowledge."
            ),
            "criteria": {
                "supported": "The evidence states or clearly entails this claim.",
                "not_supported": "The evidence is on the topic but does not state or entail this claim.",
                "contradicted": "The evidence states something that conflicts with this claim.",
            },
        }
    return questions


def score_run(run: dict[str, Any], k: int) -> dict[str, Any]:
    facts = run.get("_facts") or [
        {"fact_id": f["fact_id"], "statement": f["statement"]} for f in run["per_fact"]
    ]
    pages = run.get("pages") or []
    evidence = "\n\n".join(
        f"[{p['title']}] {p['url']}\n{p['text']}" for p in pages if p.get("text")
    )[:MAX_EVIDENCE_CHARS]
    state = build_state(run.get("query", ""), facts, evidence)
    questions = build_questions(len(facts))

    samples = [a for a in (judge_once(state, questions) for _ in range(k)) if a]

    per_fact = []
    for index, fact in enumerate(facts, start=1):
        labels = [choice_of(s.get(f"fact_{index}")) for s in samples]
        valid = [label for label in labels if label in VERDICTS]
        if not valid:
            verdict, share = "not_supported", 0.0
        else:
            counts = Counter(valid)
            top = max(counts.values())
            tied = [label for label, count in counts.items() if count == top]
            verdict = tied[0] if len(tied) == 1 else max(tied, key=lambda v: TIE[v])
            share = top / len(valid)
        lexical = next(
            (f["best_token_overlap"] for f in run["per_fact"] if f["fact_id"] == fact["fact_id"]),
            None,
        )
        per_fact.append({
            "fact_id": fact["fact_id"],
            "statement": fact["statement"],
            "verdict": verdict,
            "mode_share": round(share, 4),
            "n_samples": len(valid),
            "lexical_overlap": lexical,
        })

    return {
        "case_id": run["case_id"],
        "arm": run["arm"],
        "query": run.get("query", ""),
        "evidence_chars": len(evidence),
        "n_facts": len(facts),
        "n_supported": sum(1 for f in per_fact if f["verdict"] == "supported"),
        "n_contradicted": sum(1 for f in per_fact if f["verdict"] == "contradicted"),
        "all_supported": all(f["verdict"] == "supported" for f in per_fact),
        "per_fact": per_fact,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", default=str(RESULTS / "web_retrieval_misses_probe_text_2026-09-26.json"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default=str(RESULTS / "web_evidence_support_2026-09-26.json"))
    args = parser.parse_args()

    probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))
    runs = [r for r in probe["runs"] if r.get("pages")]
    print(f"judging web evidence for {len(runs)} searches, k={args.k}, model={JUDGE_MODEL}")

    results: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda r: score_run(r, args.k), runs):
            results.append(row)
            done += 1
            print(f"  [{done}/{len(runs)}] {row['case_id']} {row['arm']}: "
                  f"{row['n_supported']}/{row['n_facts']} supported "
                  f"({row['n_contradicted']} contradicted)")

    by_arm: dict[str, Any] = {}
    for row in results:
        arm = by_arm.setdefault(row["arm"], {
            "n_cases": 0, "facts": 0, "supported": 0, "contradicted": 0,
            "cases_all_supported": 0,
        })
        arm["n_cases"] += 1
        arm["facts"] += row["n_facts"]
        arm["supported"] += row["n_supported"]
        arm["contradicted"] += row["n_contradicted"]
        arm["cases_all_supported"] += 1 if row["all_supported"] else 0
    for arm in by_arm.values():
        arm["fact_support_rate"] = round(arm["supported"] / arm["facts"], 4) if arm["facts"] else None
        arm["fact_contradiction_rate"] = round(arm["contradicted"] / arm["facts"], 4) if arm["facts"] else None
        arm["case_full_support_rate"] = round(arm["cases_all_supported"] / arm["n_cases"], 4) if arm["n_cases"] else None

    # Where lexical overlap looked strong, did the judge agree? That is the
    # validity question the 0.12 floor cannot answer.
    pairs = [
        (f["lexical_overlap"], f["verdict"])
        for r in results for f in r["per_fact"] if f["lexical_overlap"] is not None
    ]
    high_lex = [v for o, v in pairs if o >= 0.6]
    low_lex = [v for o, v in pairs if o < 0.6]

    report = {
        "probe": "web_evidence_support",
        "date": "2026-09-26",
        "source_probe": Path(args.probe).name,
        "judge_model": JUDGE_MODEL,
        "k_samples": args.k,
        "cost": "judge calls only; no generation, no AICredits spend",
        "n_searches": len(results),
        "evidence_char_cap": MAX_EVIDENCE_CHARS,
        "by_arm": by_arm,
        "lexical_vs_support": {
            "high_overlap_ge_0.6": {
                "n": len(high_lex),
                "supported": sum(1 for v in high_lex if v == "supported"),
            },
            "low_overlap_lt_0.6": {
                "n": len(low_lex),
                "supported": sum(1 for v in low_lex if v == "supported"),
            },
        },
        "results": results,
    }
    out = Path(args.output)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print("WEB EVIDENCE SUPPORT (judged, k=%d)" % args.k)
    print("=" * 74)
    for arm, s in by_arm.items():
        print(f"\n{arm}")
        print(f"  facts supported by web evidence : {s['supported']}/{s['facts']} = {s['fact_support_rate']}")
        print(f"  facts contradicted              : {s['contradicted']}/{s['facts']} = {s['fact_contradiction_rate']}")
        print(f"  cases with ALL facts supported  : {s['cases_all_supported']}/{s['n_cases']} = {s['case_full_support_rate']}")
    print("\nlexical overlap vs judged support:")
    for name, block in report["lexical_vs_support"].items():
        share = round(block["supported"] / block["n"], 4) if block["n"] else None
        print(f"  {name:22} supported {block['supported']}/{block['n']} = {share}")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
