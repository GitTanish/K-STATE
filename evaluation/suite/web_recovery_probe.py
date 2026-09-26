"""Probe: can the CRAG web path rescue cases where local retrieval missed the evidence?

Zero LLM cost. Drives the real `graph.web_search_docs` (DuckDuckGo + trafilatura)
against the cases whose required-fact anchors were absent from the frozen
10-chunk local context, and scores the results deterministically against the
gold manifest - no judge model, no gpt-4o, no AICredits spend.

Two query arms, because the raw question may simply be the wrong thing to send
to a web search engine:
  A  raw        - the dataset question verbatim (what a naive integration does)
  B  targeted   - the required_fact statements whose anchors were missing
                  (the deterministic, LLM-free analogue of rewrite_query_node)

Scoring, all deterministic, reusing `overlaps()` / `content_tokens()` from
evidence_gate.py so the lexical floor matches the production gate:
  anchor_hit     - the fact's verbatim anchor_text appears in a fetched page
  lexical_hit    - overlaps(fact_statement, page_text, floor=0.12)
  case_yield     - at least one page with non-zero overlap on a missing fact

Also answers whether the nominal web_page_chars cap would have truncated the
operative evidence, by re-scoring every page truncated to that cap.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from evidence_gate import content_tokens, overlaps, normalize_math  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
FLOOR = 0.12
ARM_A = "raw_question"
ARM_B = "targeted_missing_facts"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_math(text)).strip().lower()


def missing_facts(case_id: str, manifest_by_case: dict[str, Any],
                  atomic: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    """Required facts whose gold anchor was absent from that arm's local context."""
    judged = atomic["by_arm"]
    rows = {(r["case_id"], r["arm"]): r for r in atomic["rows"]}
    row = rows.get((case_id, arm))
    if row is None:
        return []
    states = {f["fact_id"]: f for f in row["per_fact"]}
    out = []
    for fact in manifest_by_case.get(case_id, {}).get("required_facts", []):
        judged_fact = states.get(fact["fact_id"])
        if judged_fact is not None and judged_fact["anchor_in_context"]:
            continue
        out.append({
            "fact_id": fact["fact_id"],
            "statement": fact["statement"],
            "anchor_text": next(
                (a.get("anchor_text", "") for a in (fact.get("gold_anchors") or [])), ""
            ),
        })
    return out


def score_pages(pages: list[dict[str, Any]], facts: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic per-fact scoring against fetched page text."""
    per_fact = []
    for fact in facts:
        wanted = content_tokens(fact["statement"])
        anchor = norm(fact["anchor_text"])
        best_overlap, anchor_hit, best_page = 0.0, False, None
        for page in pages:
            text = page["text"]
            if not text:
                continue
            share = (len(wanted & content_tokens(text)) / len(wanted)) if wanted else 0.0
            if share > best_overlap:
                best_overlap, best_page = share, page["url"]
            if anchor and len(anchor) > 40 and anchor in norm(text):
                anchor_hit = True
        per_fact.append({
            "fact_id": fact["fact_id"],
            "statement": fact["statement"],
            "best_token_overlap": round(best_overlap, 4),
            "lexical_hit": best_overlap >= FLOOR,
            "anchor_text_hit": anchor_hit,
            "best_page": best_page,
        })
    return {
        "per_fact": per_fact,
        "n_lexical_hits": sum(1 for f in per_fact if f["lexical_hit"]),
        "n_anchor_hits": sum(1 for f in per_fact if f["anchor_text_hit"]),
        "any_yield": any(f["lexical_hit"] for f in per_fact),
    }


async def probe_arm(graph_mod, query: str, arm_name: str, case_id: str) -> dict[str, Any]:
    """One paced web search. Bypasses the in-memory cache: Defect 1 means the
    cache key omits `timelimit`, so a cached entry could silently answer a
    different question shape than the one under test."""
    graph_mod._search_cache.clear()
    started = time.perf_counter()
    status = "ok"
    note = ""
    try:
        docs = await graph_mod.web_search_docs(query, timelimit="")
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if "Ratelimit" in name:
            status = "ratelimited"
        elif "Timeout" in name:
            status = "timeout"
        else:
            status = f"error:{name}"
        note = str(exc)[:200]
        docs = []
    elapsed = time.perf_counter() - started

    pages = []
    for doc in docs or []:
        text = doc.page_content or ""
        pages.append({
            "url": str(doc.metadata.get("source", "")),
            "title": str(doc.metadata.get("title", "")),
            "chars": len(text),
            "text": text,
        })
    snippet_only = [p for p in pages if p["chars"] < 400]
    return {
        "case_id": case_id,
        "arm": arm_name,
        "query": query,
        "status": status,
        "note": note,
        "elapsed_s": round(elapsed, 2),
        "n_docs": len(pages),
        "n_enriched": sum(1 for p in pages if p["chars"] >= 400),
        "total_chars": sum(p["chars"] for p in pages),
        "max_page_chars": max((p["chars"] for p in pages), default=0),
        "snippet_only_pages": len(snippet_only),
        "pages": pages,
    }


def summarize(runs: list[dict[str, Any]], cap: int, retain_text: bool) -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    for run in runs:
        facts = run.pop("_facts")
        scored = score_pages(run["pages"], facts)
        capped = score_pages(
            [{**p, "text": p["text"][:cap]} for p in run["pages"]], facts
        )
        run["capped_would_still_hit"] = capped["n_lexical_hits"]
        run.update(scored)
        if not retain_text:
            run.pop("pages")
        arm = by_arm.setdefault(run["arm"], {
            "n_cases": 0, "searches_ok": 0, "cases_with_any_yield": 0,
            "cases_with_anchor_hit": 0, "facts_total": 0, "facts_lexical_hit": 0,
            "facts_anchor_hit": 0, "total_chars": 0, "max_page_chars": 0,
            "facts_lost_to_cap": 0, "statuses": {},
        })
        arm["n_cases"] += 1
        arm["searches_ok"] += 1 if run["status"] == "ok" else 0
        arm["statuses"][run["status"]] = arm["statuses"].get(run["status"], 0) + 1
        arm["cases_with_any_yield"] += 1 if run["any_yield"] else 0
        arm["cases_with_anchor_hit"] += 1 if run["n_anchor_hits"] else 0
        arm["facts_total"] += len(facts)
        arm["facts_lexical_hit"] += run["n_lexical_hits"]
        arm["facts_anchor_hit"] += run["n_anchor_hits"]
        arm["facts_lost_to_cap"] += run["n_lexical_hits"] - run["capped_would_still_hit"]
        arm["total_chars"] += run["total_chars"]
        arm["max_page_chars"] = max(arm["max_page_chars"], run["max_page_chars"])
    for arm in by_arm.values():
        arm["case_yield_rate"] = round(arm["cases_with_any_yield"] / arm["n_cases"], 4) if arm["n_cases"] else None
        arm["fact_lexical_recall"] = round(arm["facts_lexical_hit"] / arm["facts_total"], 4) if arm["facts_total"] else None
        arm["fact_anchor_recall"] = round(arm["facts_anchor_hit"] / arm["facts_total"], 4) if arm["facts_total"] else None
    return by_arm


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atomic", default=str(RESULTS / "atomic_final_production_eval_gpt4omini_2026-09-26.json"))
    parser.add_argument("--local-arm", default="baseline")
    parser.add_argument("--delay", type=float, default=2.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retain-text", action="store_true",
                        help="keep fetched page text in the artifact for downstream judging")
    parser.add_argument("--output", default=str(RESULTS / "web_retrieval_misses_probe_2026-09-26.json"))
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    atomic = json.loads(Path(args.atomic).read_text(encoding="utf-8"))
    manifest_by_case = {c["case_id"]: c for c in manifest["cases"]}
    question_by_case = {c["id"]: c["question"] for c in dataset["questions"]}

    case_ids = sorted({r["case_id"] for r in atomic["rows"] if r["arm"] == args.local_arm})
    targets = []
    for case_id in case_ids:
        gaps = missing_facts(case_id, manifest_by_case, atomic, args.local_arm)
        if gaps:
            targets.append((case_id, gaps))
    if args.limit:
        targets = targets[: args.limit]

    print(f"local arm={args.local_arm}: {len(case_ids)} cases, "
          f"{len(targets)} have >=1 missing-fact anchor, "
          f"{sum(len(g) for _, g in targets)} missing facts total")
    print("cases:", [c for c, _ in targets])

    import graph as graph_mod  # imported late: builds the retriever and the graph

    cap = graph_mod.config.web_page_chars
    runs: list[dict[str, Any]] = []
    total = len(targets) * 2
    step = 0
    for case_id, gaps in targets:
        arms = [
            (ARM_A, question_by_case.get(case_id, "")),
            (ARM_B, " ".join(f["statement"] for f in gaps)),
        ]
        for arm_name, query in arms:
            step += 1
            print(f"  [{step}/{total}] {case_id} {arm_name}: {query[:70]}")
            run = await probe_arm(graph_mod, query, arm_name, case_id)
            run["_facts"] = gaps
            runs.append(run)
            print(f"      status={run['status']} docs={run['n_docs']} "
                  f"enriched={run['n_enriched']} chars={run['total_chars']} "
                  f"max_page={run['max_page_chars']}")
            await asyncio.sleep(args.delay)

    by_arm = summarize(runs, cap, args.retain_text)
    both = sum(
        1 for case_id, _ in targets
        if any(r["any_yield"] for r in runs if r["case_id"] == case_id and r["arm"] == ARM_B)
    )
    report = {
        "probe": "web_retrieval_misses",
        "date": "2026-09-26",
        "cost": "zero LLM spend; DuckDuckGo scraping only",
        "local_arm_examined": args.local_arm,
        "n_target_cases": len(targets),
        "n_missing_facts": sum(len(g) for _, g in targets),
        "lexical_floor": FLOOR,
        "nominal_web_page_chars_cap": cap,
        "cap_actually_applied": False,
        "cap_finding": (
            "graph._fetch_page_text accepts char_cap but never truncates, and "
            "_enrich writes full extracted text into page_content, so "
            "config.web_page_chars is dead config and the per-search token cost "
            "is unbounded. facts_lost_to_cap measures what a real cap would cost."
        ),
        "scoring": "deterministic; evidence_gate.overlaps/content_tokens, no judge model",
        "by_arm": by_arm,
        "targeted_arm_yield_cases": both,
        "runs": runs,
    }
    out = Path(args.output)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print(f"WEB RECOVERY PROBE  ({len(targets)} local-miss cases, floor={FLOOR})")
    print("=" * 74)
    for arm, s in by_arm.items():
        print(f"\n{arm}")
        print(f"  searches ok            : {s['searches_ok']}/{s['n_cases']}  {s['statuses']}")
        print(f"  case yield rate        : {s['cases_with_any_yield']}/{s['n_cases']} = {s['case_yield_rate']}")
        print(f"  fact lexical recall    : {s['facts_lexical_hit']}/{s['facts_total']} = {s['fact_lexical_recall']}")
        print(f"  fact verbatim-anchor   : {s['facts_anchor_hit']}/{s['facts_total']} = {s['fact_anchor_recall']}")
        print(f"  chars: total={s['total_chars']} max_page={s['max_page_chars']} (nominal cap {cap})")
        print(f"  facts a real {cap}-char cap would lose: {s['facts_lost_to_cap']}")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    asyncio.run(main())
