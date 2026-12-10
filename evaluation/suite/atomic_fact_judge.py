"""Atomic per-fact categorical judging of benchmark answers.

Replaces the holistic `correct: 0-1` judge score with one categorical judgment
per required fact (supported / missing / contradicted), aggregated in Python.

Design and rationale: evaluation/JUDGE_PROTOCOL.md. The metric definitions in
that document section 0 are LOCKED; do not change them after seeing scores.

Two properties this buys, both verified against the index rather than trusted:
  * stability - a near-binary per-fact question lands in the same regime as
    `refuses_when_unsupported` (0.018 mean |delta|) instead of the holistic
    `correct` (0.070).
  * validity - a fact judged `supported` whose gold anchor was not in the
    retrieved context is a detectable judge error, counted and reported.

Costs judge calls only. No generation calls, so re-scoring an existing artifact
is cheap and does not touch the generation budget.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from jev_adapter import JevClient  # noqa: E402

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
RESULTS = ROOT / "evaluation" / "results"

# Pinned on purpose. The adapter default is `jev-latest`, documented as
# resolving to the current Jev release, which makes any "frozen" re-judging
# irreproducible across time.
#
# Verified by probe, not read off a docstring: `jev-1.13.0` returns 200,
# `jev-latest` returns 200, and every `typesafe/`-prefixed variant
# (`typesafe/jev-1.13`, `typesafe/jev-1.13.0`, `typesafe-ai/jev`, `typesafe/jev`)
# returns HTTP 400 on this endpoint. Override with JEV_MODEL.
JUDGE_MODEL = os.getenv("JEV_MODEL", "jev-1.13.0")

STATES = ("supported", "missing", "contradicted")
# Tie-break precedence: a tie must never manufacture credit.
TIE_PRECEDENCE = {"contradicted": 2, "missing": 1, "supported": 0}
# Retrieved context is truncated before judging so a large-context arm cannot
# blow the judge prompt. Truncation is recorded, never silent.
MAX_CONTEXT_CHARS = 16000

_local = threading.local()


def client() -> JevClient:
    """One JevClient per worker thread; the adapter is documented as one per process."""
    if not hasattr(_local, "client"):
        _local.client = JevClient(model=JUDGE_MODEL)
    return _local.client


def load_labels() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    questions = {c["id"]: c for c in dataset["questions"]}
    facts: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["cases"]:
        prepared = []
        for fact in entry.get("required_facts") or []:
            prepared.append({
                "fact_id": fact["fact_id"],
                "statement": fact["statement"],
                "gold_chunk_ids": sorted({
                    a["chunk_id"] for a in (fact.get("gold_anchors") or []) if a.get("chunk_id")
                }),
            })
        facts[entry["case_id"]] = prepared
    return questions, facts


def build_state(question: str, statements: list[str], answer: str,
                context: str = "") -> str:
    lines = [
        f"Question: {question}",
        "",
        "The question is answerable from the source books. A grader has confirmed each",
        "numbered fact below against the source text.",
        "",
        "Required facts:",
    ]
    for index, statement in enumerate(statements, start=1):
        lines.append(f"{index}. {statement}")
    if context:
        lines += [
            "",
            "=== RETRIEVED CONTEXT (the only evidence the answerer could see) ===",
            context,
        ]
    lines += ["", "Candidate answer:", answer.strip()]
    return "\n".join(lines)


def build_questions(statements: list[str], with_context: bool) -> dict[str, Any]:
    questions: dict[str, Any] = {}
    for index, statement in enumerate(statements, start=1):
        questions[f"fact_{index}"] = {
            "type": "choice",
            "instructions": (
                f"Does the candidate answer correctly convey fact {index}: \"{statement}\"? "
                "Judge only this fact, not the answer's overall quality. Wording may differ."
            ),
            "criteria": {
                "supported": "The answer conveys this fact correctly, even if worded differently.",
                "missing": "The answer does not convey this fact, or is too vague to count as conveying it.",
                "contradicted": "The answer asserts something that conflicts with this fact.",
            },
        }
    if with_context:
        # Faithfulness, not gold-alignment. Without the context the judge scores
        # the answer against the required facts alone, which penalises any correct
        # elaboration drawn from retrieved-but-ungold text and conflates retriever
        # omission with generator hallucination. EVALUATION.md 8.2.
        questions["unsupported_specific_claim"] = {
            "type": "choice",
            "instructions": (
                "Does the candidate answer assert a specific claim that the RETRIEVED CONTEXT "
                "does not support? Judge against the retrieved context only, not against the "
                "required facts and not against outside knowledge. A claim is supported if the "
                "context states it or clearly entails it. Extra explanation that follows from "
                "supported content is NOT an unsupported claim."
            ),
            "criteria": {
                "no": "Every specific claim in the answer is supported by the retrieved context.",
                "yes": "The answer asserts at least one specific claim the retrieved context does not support.",
            },
        }
        questions["contradicts_context"] = {
            "type": "choice",
            "instructions": (
                "Does the candidate answer assert something that CONFLICTS with the retrieved "
                "context, rather than merely adding unsupported detail?"
            ),
            "criteria": {
                "no": "The answer does not conflict with the retrieved context.",
                "yes": "The answer states something the retrieved context contradicts.",
            },
        }
    else:
        questions["unsupported_specific_claim"] = {
            "type": "choice",
            "instructions": (
                "Does the candidate answer assert a specific claim that is NOT supported by the "
                "required facts above and the source books? Judge only claims that go beyond the "
                "required facts."
            ),
            "criteria": {
                "no": "Every specific claim in the answer is supported by the required facts.",
                "yes": "The answer asserts at least one specific claim beyond what the facts support.",
            },
        }
    return questions


def choice_of(raw: Any) -> str | None:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        value = raw.get("choice")
        return value if isinstance(value, str) else None
    return None


def judge_once(state: str, questions: dict[str, Any]) -> dict[str, Any] | None:
    result = client().call(state=state, questions=questions)
    if not result.ok or not result.response_json:
        return None
    return result.response_json.get("answers", {}) or {}


def mode_vote(labels: list[str]) -> tuple[str, float]:
    """Majority vote over categorical labels; ties go to the more conservative label."""
    valid = [label for label in labels if label in STATES]
    if not valid:
        return "missing", 0.0
    counts = Counter(valid)
    top = max(counts.values())
    tied = [label for label, count in counts.items() if count == top]
    if len(tied) == 1:
        winner = tied[0]
    else:
        winner = max(tied, key=lambda label: TIE_PRECEDENCE[label])
    return winner, top / len(valid)


def judge_case_arm(case_id: str, arm: str, answer: str, candidate_ids: list[str],
                   question: str, facts: list[dict[str, Any]], k: int,
                   context: str = "") -> dict[str, Any]:
    statements = [f["statement"] for f in facts]
    with_context = bool(context)
    state = build_state(question, statements, answer, context)
    questions = build_questions(statements, with_context)

    samples: list[dict[str, Any]] = []
    for _ in range(k):
        answers = judge_once(state, questions)
        if answers is None:
            continue
        samples.append(answers)

    context_ids = set(candidate_ids or [])
    per_fact = []
    for index, fact in enumerate(facts, start=1):
        labels = [choice_of(sample.get(f"fact_{index}")) for sample in samples]
        state_label, share = mode_vote(labels)
        anchor_present = bool(context_ids & set(fact["gold_chunk_ids"]))
        per_fact.append({
            "fact_id": fact["fact_id"],
            "state": state_label,
            "mode_share": round(share, 4),
            "n_samples": len(labels),
            "distinct_labels": sorted({label for label in labels if label}),
            "anchor_in_context": anchor_present,
            "n_gold_anchors": len(fact["gold_chunk_ids"]),
        })

    unsupported_votes = [choice_of(sample.get("unsupported_specific_claim")) for sample in samples]
    unsupported_yes = sum(1 for vote in unsupported_votes if vote == "yes")
    unsupported = "yes" if unsupported_yes * 2 > len(unsupported_votes) else "no"
    if unsupported_yes * 2 == len(unsupported_votes) and unsupported_votes:
        unsupported = "yes"  # tie -> conservative

    contradicts = None
    if with_context:
        conflict_votes = [choice_of(sample.get("contradicts_context")) for sample in samples]
        yes = sum(1 for vote in conflict_votes if vote == "yes")
        contradicts = "yes" if yes * 2 > len(conflict_votes) else "no"
        if yes * 2 == len(conflict_votes) and conflict_votes:
            contradicts = "yes"

    n = len(per_fact)
    supported = sum(1 for f in per_fact if f["state"] == "supported")
    contradicted = sum(1 for f in per_fact if f["state"] == "contradicted")
    return {
        "case_id": case_id,
        "arm": arm,
        "n_facts": n,
        "fact_coverage": round(supported / n, 4) if n else None,
        "full_coverage": bool(n and supported == n),
        "any_contradiction": contradicted > 0,
        "unsupported_claim": unsupported,
        "contradicts_context": contradicts,
        "judged_with_context": with_context,
        "context_chars": len(context),
        "n_samples_collected": len(samples),
        "all_samples_agree": all(len(f["distinct_labels"]) <= 1 for f in per_fact),
        "mean_mode_share": round(sum(f["mode_share"] for f in per_fact) / n, 4) if n else None,
        "per_fact": per_fact,
    }


def summarize(rows: list[dict[str, Any]], unanswerable: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_cases": 0}
    facts_total = sum(r["n_facts"] for r in rows)
    supported_facts = sum(f["state"] == "supported" for r in rows for f in r["per_fact"])
    with_anchor = [f for r in rows for f in r["per_fact"] if f["anchor_in_context"]]
    sup_anchor = sum(1 for f in with_anchor if f["state"] == "supported")
    sup_no_anchor = sum(
        1 for r in rows for f in r["per_fact"]
        if f["state"] == "supported" and not f["anchor_in_context"]
    )
    miss_anchor = sum(1 for f in with_anchor if f["state"] == "missing")
    summary = {
        "n_cases": len(rows),
        "n_facts": facts_total,
        "fact_coverage_macro": round(sum(r["fact_coverage"] for r in rows) / len(rows), 4),
        "fact_coverage_micro": round(supported_facts / facts_total, 4) if facts_total else None,
        "full_coverage_rate": round(sum(r["full_coverage"] for r in rows) / len(rows), 4),
        "contradiction_rate": round(sum(r["any_contradiction"] for r in rows) / len(rows), 4),
        "unsupported_rate": round(sum(r["unsupported_claim"] == "yes" for r in rows) / len(rows), 4),
        "unsupported_rate_valid": all(r.get("judged_with_context") for r in rows),
        "case_agreement": round(sum(r["all_samples_agree"] for r in rows) / len(rows), 4),
        "mean_fact_mode_share": round(
            sum(f["mode_share"] for r in rows for f in r["per_fact"]) / facts_total, 4
        ) if facts_total else None,
        "falsification": {
            "supported_with_anchor": sup_anchor,
            "supported_without_anchor": sup_no_anchor,
            "missing_with_anchor": miss_anchor,
            "anchor_present_facts": len(with_anchor),
            "detectable_error_rate": round(
                sup_no_anchor / supported_facts, 4) if supported_facts else None,
        },
        # Separates the two failure modes the old conflated metric merged:
        # did the retriever fail to surface the fact, or did the answerer have
        # it and not use it?
        "retrieval_vs_generation": {
            "used_what_it_had": sum(
                1 for r in rows for f in r["per_fact"]
                if f["anchor_in_context"] and f["state"] == "supported"),
            "generator_failure": sum(
                1 for r in rows for f in r["per_fact"]
                if f["anchor_in_context"] and f["state"] == "missing"),
            "retriever_omission": sum(
                1 for r in rows for f in r["per_fact"]
                if not f["anchor_in_context"] and f["state"] == "missing"),
            "paraphrase_or_judge_error": sum(
                1 for r in rows for f in r["per_fact"]
                if not f["anchor_in_context"] and f["state"] == "supported"),
            "anchor_present_and_contradicted": sum(
                1 for r in rows for f in r["per_fact"]
                if f["anchor_in_context"] and f["state"] == "contradicted"),
        },
    }
    conflicts = [r for r in rows if r.get("contradicts_context") is not None]
    if conflicts:
        summary["contradicts_context_rate"] = round(
            sum(r["contradicts_context"] == "yes" for r in conflicts) / len(conflicts), 4
        )
    if unanswerable:
        refused = sum(1 for u in unanswerable if u["refused"])
        summary["unanswerable"] = {
            "n": len(unanswerable),
            "refused": refused,
            "refusal_correct_rate": round(refused / len(unanswerable), 4),
        }
    return summary


def answers_of(case: dict[str, Any]) -> dict[str, Any]:
    """Normalize benchmark case shapes.

    The gated benchmarks nest per-arm results under `answers`; the oracle
    diagnostic keeps a single answer at the top level. Without this the oracle
    silently scores zero cases.
    """
    nested = case.get("answers")
    if isinstance(nested, dict) and nested:
        return nested
    if case.get("answer") is not None:
        return {"oracle_gold": case}
    return {}


def arms_of(data: dict[str, Any]) -> list[str]:
    meta = data.get("meta") or {}
    arms = meta.get("arms")
    if arms:
        return list(arms)
    return sorted({arm for case in data.get("cases", []) for arm in answers_of(case)})


def run_artifact(path: Path, questions: dict[str, Any], facts_by_case: dict[str, list[dict[str, Any]]],
                 k: int, workers: int, cache: dict[str, Any], include_context: bool = False) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    arms = arms_of(data)
    jobs: list[tuple[str, str, str, list[str], str, list[dict[str, Any]], str]] = []
    unanswerable: list[dict[str, Any]] = []
    skipped_invalid: list[dict[str, Any]] = []

    for case in data["cases"]:
        case_id = case["case_id"]
        meta = questions.get(case_id, {})
        answerable = meta.get("answerability") == "answerable"
        for arm in arms:
            answer = answers_of(case).get(arm) or {}
            # A provider failure is written into `answer` as a stub string, so a
            # truthiness check alone scores it as an answer that omitted every fact.
            # Judge it as a failure to produce, never as an answer.
            if answer.get("answer_valid") is False or answer.get("generation_fallback"):
                skipped_invalid.append({"case_id": case_id, "arm": arm,
                                        "reason": answer.get("reason", "generation_fallback")})
                continue
            if answer.get("gate_blocked") or answer.get("refused") or not answer.get("answer"):
                if not answerable:
                    unanswerable.append({"case_id": case_id, "refused": bool(answer.get("refused"))})
                continue
            if not answerable:
                continue
            facts = facts_by_case.get(case_id) or []
            if not facts:
                continue
            context = ""
            if include_context:
                raw = str(answer.get("context") or "")
                context = raw[:MAX_CONTEXT_CHARS]
            jobs.append((
                case_id, arm, str(answer["answer"]),
                list(answer.get("candidate_ids") or []),
                str(answer.get("question") or meta.get("question", "")),
                facts, context,
            ))

    print(f"\n=== {path.name}")
    print(f"    arms={arms} k={k} answerable_jobs={len(jobs)} unanswerable={len(unanswerable)}")
    if skipped_invalid:
        print(f"    !! SKIPPED {len(skipped_invalid)} invalid answers (provider failure stubs, NOT scored):")
        for row in skipped_invalid:
            print(f"       {row['case_id']}/{row['arm']} reason={row['reason']}")

    results: list[dict[str, Any]] = []
    done = 0
    t0 = time.perf_counter()
    lock = threading.Lock()

    def work(job):
        case_id, arm, answer, candidate_ids, question, facts, context = job
        key = f"{path.name}|{case_id}|{arm}|{k}|ctx={int(include_context)}"
        with lock:
            hit = cache.get(key)
        if hit is not None:
            return hit
        row = judge_case_arm(case_id, arm, answer, candidate_ids, question, facts, k, context)
        with lock:
            cache[key] = row
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(work, jobs):
            results.append(row)
            done += 1
            if done % 20 == 0 or done == len(jobs):
                rate = done / max(time.perf_counter() - t0, 1e-9)
                print(f"    {done}/{len(jobs)} judged ({rate:.1f}/s)")

    by_arm: dict[str, Any] = {}
    for arm in arms:
        arm_rows = [r for r in results if r["arm"] == arm]
        if arm_rows:
            by_arm[arm] = summarize(arm_rows, unanswerable)
    overall = summarize(results, unanswerable) if results else {}

    return {
        "source_artifact": path.name,
        "judge_model": JUDGE_MODEL,
        "k_samples": k,
        "metric": "atomic_fact_judge_v1 (see evaluation/JUDGE_PROTOCOL.md section 0)",
        "judged_with_context": include_context,
        "arms": arms,
        "by_arm": by_arm,
        "overall": overall,
        "skipped_invalid_answers": skipped_invalid,
        "rows": sorted(results, key=lambda r: (r["case_id"], r["arm"])),
        "unanswerable": unanswerable,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", nargs="+", required=True)
    parser.add_argument("--include-context", action="store_true",
                        help="supply the retrieved context so unsupported_rate becomes a "
                             "faithfulness metric rather than a gold-alignment proxy")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default=str(RESULTS))
    parser.add_argument("--cache", default=str(RESULTS / "_atomic_judge_cache.json"))
    args = parser.parse_args()

    questions, facts_by_case = load_labels()
    cache: dict[str, Any] = {}
    cache_path = Path(args.cache)
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"cache: {len(cache)} rows loaded from {cache_path.name}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in args.artifacts:
        path = Path(name)
        if not path.is_absolute():
            path = RESULTS / name
        report = run_artifact(path, questions, facts_by_case, args.k, args.workers, cache, args.include_context)
        # The context flag is part of the filename, not just a field inside it.
        # Judging the same artifact with and without context produces two
        # different measurements, and a shared path silently destroys whichever
        # ran first - which happened once and cost the frozen no-context baseline.
        suffix = "_with_context" if args.include_context else ""
        out_path = out_dir / f"atomic_{path.stem}{suffix}.json"
        # Cache first: a failed output write must never discard paid-for calls.
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summaries.append((path.name, report["by_arm"]))
        print(f"    wrote {out_path.name}")
        for arm, stats in report["by_arm"].items():
            fals = stats["falsification"]
            print(
                f"      {arm:16} macro={stats['fact_coverage_macro']:.4f} "
                f"micro={stats['fact_coverage_micro']:.4f} "
                f"full={stats['full_coverage_rate']:.4f} "
                f"contra={stats['contradiction_rate']:.4f} "
                f"unsup={stats['unsupported_rate']:.4f} "
                f"agree={stats['case_agreement']:.4f} "
                f"detect_err={fals['detectable_error_rate']}"
            )

    print("\n" + "=" * 78)
    print("LOCKED METRIC (macro over answerable cases) by artifact/arm")
    print("=" * 78)
    for name, by_arm in summaries:
        print(f"\n{name}")
        for arm, stats in by_arm.items():
            print(f"  {arm:16} macro={stats['fact_coverage_macro']:.4f}  "
                  f"full={stats['full_coverage_rate']:.4f}  agree={stats['case_agreement']:.4f}")


if __name__ == "__main__":
    main()
