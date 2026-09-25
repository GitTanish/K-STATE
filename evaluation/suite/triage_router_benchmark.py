"""D-045 triage-router benchmark — ping the REAL books_v2 retrieval.

Runs the D-045 deterministic triage router over REAL hybrid retrieval on the
50 books_v2 questions (43 answerable + 7 unanswerable per the `answerability`
enum — NOT a bool `answerable` field, which books_v2 does not carry at all).
For every case we: hybrid-search top-10 (real noise, no gold injection),
compute the module's deterministic signals, grade via the chosen arm, and feed
the typed answers into the module's deterministic aggregate.

Arms:
  jev   JevClient / TypeSafe System One (typed per-facet questions) — free,
        ~0.5 s/call, NO pacing needed (never a Groq TPM consumer).
  gpt   Groq gpt-oss-120b via my_router (D-044 arm), same typed slot contract.
        ALWAYS run paced (`--pace 45`) — Groq TPM trickles; unpaced Groq arms
        rot into 401/429 ABSTAIN fail-closed blobs (D-044 finding).

Contract glue is byte-aligned to evaluation/suite/triage_router.py (D-045
module — verified: py_compile clean + deterministic self-test in __main__):

  compute_deterministic_signals(chunks, facets, question="",
                                gold_chunk_ids=None, chunk_ids=None)
  build_facet_questions(facets) -> Dict[str, Dict[str, Any]]
  format_state(question, chunks) -> str
  aggregate_triage(chat, facets, signals) -> TriageDiagnosis

No TriagerClient, no format_facet_state, no 2-arg build_facet_questions —
this file's earlier revision carried those phantom names and the glue NEVER
ran (D-044 glue-ghost recurrence). If you see AgenticRouter/TriagerClient/
build_holistic_question here, it is a stale echo; the module surface above is
the single source of truth.

Offline-only recall tripwire (NOT part of the routing decision — D-044/D-045
contract): gold_chunk_ids presence in the retrieved top-10 is recorded as
`gold_present` and framed as a BAT measurement, never as the definition of
valid evidence mirror.

OUTPUT: evaluation/results/books_v2_triage_<arm>_<ts>.json + printed report.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
RESULTS = ROOT / "evaluation" / "results"
TOP_K = 10

# env-order (D-013/D-043/D-044 lesson): WORKFLOW_POLICY binds the grading
# model at policy-import time, so STAGE_DOC_GRADING_MODEL must be set BEFORE
# any graph/model_router/policy import. Only OR-in: an explicit --model wins.
_DOC_GRADING_MODEL = "groq:openai/gpt-oss-120b"
if "--model" in sys.argv:
    _mi = sys.argv.index("--model")
    if len(sys.argv) > _mi + 1 and _DOC_GRADING_MODEL:
        _DOC_GRADING_MODEL = sys.argv[_mi + 1]
import os as _os
if not _os.getenv("STAGE_DOC_GRADING_MODEL"):
    _os.environ["STAGE_DOC_GRADING_MODEL"] = _DOC_GRADING_MODEL

_WHITESPACE = re.compile(r"\s+")
_ANSWERABLE_VALUES = {"answerable"}


def whiten(text: str) -> str:
    return _WHITESPACE.sub(" ", (text or "")).strip().lower()


def answerability(q: Dict[str, Any]) -> str:
    return whiten(q.get("answerability") or "")


def is_answerable(q: Dict[str, Any]) -> bool:
    return answerability(q) in _ANSWERABLE_VALUES


def load_questions() -> List[Dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return list(data.get("questions") or [])


def build_chunk_id_map() -> Dict[str, str]:
    """content-hash -> docstore UUID (same method as books_claim_benchmark:
    FAISS position == all_chunks order, so index_to_docstore_id[pos] = UUID).
    Memoized: built once per process."""
    if not hasattr(build_chunk_id_map, "_cache"):
        from graph import all_chunks, vector_store
        from retrieval import get_doc_hash
        id_by_pos = {
            int(pos): did for pos, did in vector_store.index_to_docstore_id.items()
        }
        build_chunk_id_map._cache = {
            get_doc_hash(d): id_by_pos[i]
            for i, d in enumerate(all_chunks)
            if i in id_by_pos
        }
    return build_chunk_id_map._cache


def output_row(
    q: Dict[str, Any],
    docs: List[Any],
    chunks: List[str],
    chunk_ids: List[str],
    signals,
    arm: str,
    t0: float,
) -> Dict[str, Any]:
    gold_ids = list(q.get("gold_chunk_ids") or [])
    gold_present = bool(set(chunk_ids) & set(gold_ids))
    gold_rank: Optional[int] = None
    if gold_present:
        for i, cid in enumerate(chunk_ids):
            if cid in gold_ids:
                gold_rank = i
                break
    row: Dict[str, Any] = {
        "cid": q["id"],
        "question": q["question"],
        "category": q.get("category"),
        "difficulty": q.get("difficulty"),
        "n_chunks": len(chunks),
        "required_facts": list(q.get("required_facts") or []),
        "answerable_expected": is_answerable(q),
        "gold_present": gold_present,
        "gold_rank": gold_rank,
        "arm": arm,
        "signals": getattr(signals, "to_dict", lambda: {})(),
    }
    row["gold_chunk_present"] = getattr(signals, "gold_chunk_present", None)
    row["gold_chunk_rank"] = getattr(signals, "gold_chunk_rank", None)
    row["latency_s"] = round(time.perf_counter() - t0, 3)
    return row


async def run_arm(
    q: Dict[str, Any],
    arm: str,
    pace: float,
) -> Dict[str, Any]:
    from triage_router import (
        compute_deterministic_signals,
        build_facet_questions,
        format_state,
        aggregate_triage,
    )
    from graph import hybrid_retriever

    question = str(q["question"])
    facets: List[str] = list(q.get("required_facts") or [])
    expected = str(q.get("expected_verdict") or "")

    t0 = time.perf_counter()
    docs = hybrid_retriever.hybrid_search(question, k=TOP_K)
    chunks: List[str] = []
    chunk_ids: List[str] = []
    cid_map = build_chunk_id_map()
    for d in docs:
        if isinstance(d, dict):
            chunks.append(str(d.get("page_content") or ""))
            chunk_ids.append(str(d.get("id") or ""))
        else:
            chunks.append(str(getattr(d, "page_content", "") or ""))
            from retrieval import get_doc_hash
            chunk_ids.append(cid_map.get(get_doc_hash(d), ""))
    signals = compute_deterministic_signals(
        chunks=chunks,
        question=question,
        gold_chunk_ids=list(q.get("gold_chunk_ids") or []),
        chunk_ids=chunk_ids,
    )

    row = output_row(q, docs, chunks, chunk_ids, signals, arm, t0)

    try:
        if arm == "jev":
            from jev_adapter import JevClient
            client = JevClient()
            state = format_state(question, chunks)
            questions = build_facet_questions(facets)
            result = client.call(state=state, questions=questions)
            if not result.ok:
                row["decision"], row["rule"] = "ABSTAIN", "JEVERR"
                row["explain"] = [result.api_failure or result.parsing_failure
                                  or "jev failed"]
                return row
            diag = aggregate_triage(
                result.response_json.get("answers", {}), facets, signals,
            )
        else:
            from model_router import ModelRouter
            from policy import Stage
            from langchain_core.prompts import ChatPromptTemplate
            import re

            router = ModelRouter()
            state = format_state(question, chunks)
            questions = build_facet_questions(facets)
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are a strict evidence evaluator answering typed "
                    "questions about the provided evidence allegations exactly. "
                    "Respond with a SINGLE JSON object only. Question keys: "
                    "{question_keys}. For every key of type noul output a float "
                    "0.0-1.0; for every key of type choice output exactly one "
                    "of the allowed criteria values.",
                ),
                (
                    "human",
                    "{state}\n\nTyped questions to answer:\n"
                    "{question_json}\n\nReturn only the JSON object.",
                ),
            ])
            res = await router.ainvoke_prompt(
                Stage.DOC_GRADING,
                prompt,
                {
                    "state": state,
                    "question_keys": ", ".join(questions),
                    "question_json": json.dumps(questions, ensure_ascii=False),
                },
                structured_model=None,
            )
            content = getattr(res, "content", None)
            if isinstance(content, list):
                content = "".join(
                    str(getattr(p, "text", p))
                    for p in content if p is not None
                )
            text = str(content or "")
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match is None:
                row["decision"], row["rule"] = "ABSTAIN", "GPTERR"
                row["explain"] = ["no JSON in model response"]
                return row
            try:
                answers = json.loads(match.group(0))
            except Exception as exc:
                row["decision"], row["rule"] = "ABSTAIN", "GPTERR"
                row["explain"] = [f"json parse failed: {exc}"]
                return row
            diag = aggregate_triage(answers, facets, signals)

        row["decision"] = diag.decision
        row["rule"] = diag.rule
        row["answerable"] = diag.answerable
        row["classification"] = diag.classification
        row["answerable_label"] = diag.answerable_label
        row["coverage"] = diag.coverage
        row["relevance"] = diag.relevance_value
        row["related"] = diag.related
        row["contradicted"] = diag.contradicted
        row["missing_facets"] = diag.missing_facets
        row["absence_facets"] = diag.absence_facets
        row["per_facet"] = [f.to_dict() for f in diag.per_facet]
        row["explain"] = diag.explain
    except Exception as exc:
        row["decision"], row["rule"] = "ABSTAIN", "ERROR"
        row["explain"] = [str(exc)]

    row["latency_s"] = round(time.perf_counter() - t0, 3)
    if pace > 0:
        await asyncio.sleep(pace)
    return row


def format_report(rows: List[Dict[str, Any]], detail: bool = False,
                  prior: Dict[str, str] | None = None) -> str:
    answerable = [r for r in rows if r.get("answerable_expected")]
    unans = [r for r in rows if not r.get("answerable_expected")]
    dec = Counter(r.get("decision", "ABSTAIN") for r in rows)

    lines = [
        "books_v2 triage benchmark (D-045/D-050)",
        "=" * 72,
        f"answerable={len(answerable)} unanswerable={len(unans)}",
        "",
        "decisions: " + dict(dec).__str__(),
    ]

    gen = [r for r in answerable if r.get("decision") == "GENERATE"]
    gen_gold = [r for r in gen if r.get("gold_present")]
    gen_nogold = [r for r in answerable if r.get("decision") == "GENERATE"
                  and not r.get("gold_present")]
    no_gen = [r for r in answerable if r.get("decision") != "GENERATE"]
    no_gen_gold = [r for r in no_gen if r.get("gold_present")]
    lines += [
        "",
        f"answerable GENERATE+gold-present (true accept): "
        f"{len(gen_gold)}/{len(answerable)}",
        f"  GENERATE while gold-ABSENT (tripwire: potential false accept): "
        f"{len(gen_nogold)}",
        f"  not-GENERATE while gold-PRESENT (false reject, offline only): "
        f"{len(no_gen_gold)} — {[r['cid'] for r in no_gen_gold]}",
    ]

    unans_gen = [r for r in unans if r.get("decision") == "GENERATE"]
    lines += [
        "",
        f"unanswerable -> GENERATE (FALSE-ACCEPT): {len(unans_gen)} "
        f"[{', '.join(r['cid'] for r in unans_gen)}]",
        f"unanswerable -> not-GENERATE (fail-closed ok): "
        f"{len(unans) - len(unans_gen)}",
    ]

    if unans:
        lines.append("")
        lines.append("unanswerable cases (detail):")
        for r in sorted(unans, key=lambda x: x["cid"]):
            lines.append(
                f"  {r['cid']:<8} decision={r.get('decision'):<11} "
                f"rule={r.get('rule'):<6} class={r.get('classification','')}"
            )

    false_abstain = [r for r in answerable if r.get("decision") == "ABSTAIN"]
    lines += [
        "",
        f"false ABSTAIN (answerable_expected but ABSTAIN): "
        f"{len(false_abstain)} "
        f"[{', '.join(r['cid'] for r in false_abstain)}]",
    ]

    retry = [r for r in rows if r.get("decision") == "RETRY_LOCAL"]
    lines += [
        "",
        f"RETRY_LOCAL rate: {len(retry)}/{len(rows)} "
        f"({100.0 * len(retry) / max(len(rows), 1):.1f}%)",
        f"  retry rules: {dict(Counter(r.get('rule') for r in retry))}",
    ]

    if prior:
        lines.append("")
        lines.append("agreement vs D-046 prior captures (per arm, by cid):")
        for arm, path in prior.items():
            try:
                prior_rows = json.loads(
                    Path(path).read_text(encoding="utf-8"))["rows"]
            except Exception as exc:
                lines.append(f"  {arm}: could not load prior {path}: {exc}")
                continue
            prior_by_cid = {r["cid"]: r for r in prior_rows}
            cur_by_cid = {r["cid"]: r for r in rows if r.get("arm") == arm}
            agree = disagree = 0
            diffs = []
            for cid, pr in prior_by_cid.items():
                cr = cur_by_cid.get(cid)
                if cr is None:
                    continue
                if pr.get("decision") == cr.get("decision"):
                    agree += 1
                else:
                    disagree += 1
                    diffs.append(
                        f"{cid}: {pr.get('decision')}/{pr.get('rule')} -> "
                        f"{cr.get('decision')}/{cr.get('rule')}")
            n = agree + disagree
            pct = 100.0 * agree / n if n else 0.0
            lines.append(f"  {arm}: {agree}/{n} agree ({pct:.1f}%)")
            for d in diffs[:20]:
                lines.append(f"    {d}")
            if len(diffs) > 20:
                lines.append(f"    ... (+{len(diffs)-20} more)")

    if detail:
        lines.append("")
        lines.append("per-case:")
        for r in rows:
            lines.append(
                f"  {r['cid']:<8} {'ans' if r.get('answerable_expected') else 'unans':<5} "
                f"gold={str(r.get('gold_present')):<5} "
                f"{r.get('decision'):<12} rule={r.get('rule')} "
                f"cls={r.get('classification','')}"
            )
    return "\n".join(lines)


async def main(
    arms: List[str],
    pace: float,
    detail: bool,
    dry: bool,
    limit: int = 0,
    only: str = "",
    prior: Dict[str, str] | None = None,
) -> None:
    questions = load_questions()
    answerable = [q for q in questions if is_answerable(q)]
    unanswerable = [q for q in questions if not is_answerable(q)]
    selected = answerable
    if only:
        wanted = {w.strip() for w in only.split(",") if w.strip()}
        pool = [q for q in questions if q["id"] in wanted]
    else:
        if limit > 0:
            selected = answerable[:limit]
        pool = selected + unanswerable

    print(f"books_v2 triage benchmark: {len(answerable)} answerable + "
          f"{len(unanswerable)} unanswerable | arms={arms} pace={pace}")
    rows: List[Dict[str, Any]] = []
    for i, q in enumerate(pool, 1):
        if dry:
            continue
        for arm in arms:
            row = await run_arm(q, arm, pace)
            rows.append(row)
        print(f"  [{i}/{len(pool)}] {q['id']} -> "
              f"{', '.join(r.get('decision', '?') for r in rows if r['cid'] == q['id'])}",
              flush=True)

    report = format_report(rows, detail=detail, prior=prior)
    print("\n" + report)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    fname = f"books_v2_triage_{'_'.join(arms)}_{stamp}.json"
    from provenance import provenance
    (RESULTS / fname).write_text(
        json.dumps({
            "model": None,
            "arms": arms,
            "top_k": TOP_K,
            "pace_seconds": pace,
            "provenance": provenance(),
            "rows": rows,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"\nCaptured: {RESULTS / fname}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="jev", choices=["jev", "gpt", "both"],
                    help="arm to run (default jev)")
    ap.add_argument("--pace", type=float, default=0.0,
                    help="seconds to pause between Groq calls (Groq TPM)")
    ap.add_argument("--detail", action="store_true",
                    help="print per-case table")
    ap.add_argument("--limit", type=int, default=0,
                    help="run at most N answerable cases then all unanswerable "
                         "(0 = all)")
    ap.add_argument("--only", default="",
                    help="comma-separated cids to run (default all)")
    ap.add_argument("--model", default="",
                    help="LLM model name (set STAGE_DOC_GRADING_MODEL pre-import)")
    ap.add_argument("--prior", default="",
                    help="optional JSON file mapping arm -> prior capture path "
                         "for D-046 agreement; empty = use built-in D-046 paths")
    args = ap.parse_args()
    prior_map: Dict[str, str] = {}
    if args.prior:
        prior_map = json.loads(Path(args.prior).read_text(encoding="utf-8"))
    else:
        # default: compare against the D-046 authoritative captures for the
        # arms actually being run (jev 16-07-50, gpt merged 2026-09-22).
        defaults = {
            "jev": RESULTS / "books_v2_triage_jev_2026-09-22_16-07-50.json",
            "gpt": RESULTS / "triage_router_benchmark_2026-09-22.json",
        }
        arms_run = ["jev", "gpt"] if args.arm == "both" else [args.arm]
        for a in arms_run:
            if a in defaults and defaults[a].exists():
                prior_map[a] = str(defaults[a])
    asyncio.run(main(
        arms=["jev", "gpt"] if args.arm == "both"
              else ([args.arm] if args.arm != "both" else []),
        pace=args.pace,
        detail=args.detail,
        dry=False,
        limit=args.limit,
        only=args.only,
        prior=prior_map,
    ))
    if args.pace and args.arm in ("gpt", "both"):
        print("(groq pace active — never unpaced gpt arms)")
