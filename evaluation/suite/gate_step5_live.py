"""Step 5-LIVE: paired baseline-vs-composed-gate run through the REAL graph.

The live-retrieval companion to gate_step5_paired.py (frozen contexts, f28ec38).
Both arms drive the compiled graph end-to-end per case, back-to-back in ONE
process, baseline first:

    check_domain_scope -> route -> retrieve -> agentic/grading -> refine
        -> answerability_gate -> generate

Contexts are NOT frozen: the point is to prove Stage 1 (scope), Stage 2
(provenance refusal) and Stage 3 (collective_noul) interact cleanly with live
good_docs / web_docs routing. The paired-determinism check compares each case's
upstream context sha256 across the two arms; a mismatch is counted and reported,
never silently averaged away.

Provider pins (recorded in the report, not assumed):
  * The aicredits key (OPENAI_API_KEY -> api.aicredits.in) is 401 - halted by
    owner decision 2026-10-04, re-probed 2026-10-16. The shipped default model
    for every stage is aicredits:openai/gpt-4o-mini, so ALL stages are pinned to
    nvidia:openai/gpt-oss-20b (verified working 2026-10-16), pacing nvidia=40 RPM.
  * KSTATE_STAGE_CACHE=0 (no cached replays), client max_retries=0 upstream.
  * JEV pinned to jev-1.13.0, KSTATE_JEV_NOUL_THRESHOLD=0.20.
  * KSTATE_REFINE stays at its shipped default (0): refine() is then the
    deterministic join of good_docs, so the arms share upstream byte-identically
    unless a live stage is nondeterministic - which the context sha exposes.

LABEL: LIVE-RETRIEVAL INTEGRATION EVALUATION. Upstream stages run on NIM, not the
shipped 4o-mini, so outcomes are NOT directly comparable to the 4o-mini
production baselines; the frozen-context run (f28ec38) remains the
identity-checked measurement. This run answers a routing/integration question.

Outcomes are separated: ANSWER / POLICY_ABSTENTION (reason in {jev_collective_
abstain, provenance_refusal, out_of_scope}) / OPERATIONAL_FAILURE (exception, or
a blank answer with no policy reason). Operational is NEVER an abstention.

Modes:
  check   offline: load cases, print the plan. No API calls, no graph import.
  smoke   g001 + n001 x 2 arms. Needs --yes. Writes only the smoke log.
  run     all 56 x 2. Needs --yes. Appends per-case rows to .cases.jsonl as they
          complete (crash-safe) and writes the report JSON (partial on abort).

Run:
  .venv/Scripts/python.exe evaluation/suite/gate_step5_live.py --mode check
  ... --mode smoke --yes
  ... --mode run --yes
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
CONTEXTS = RESULTS / "gate_repro_contexts.json"
DATE = "2026-10-16"
REPORT = RESULTS / f"gate_step5_live_{DATE}.json"
CASES_LOG = RESULTS / f"gate_step5_live_{DATE}.cases.jsonl"
SMOKE_LOG = RESULTS / f"gate_step5_live_{DATE}.smoke.jsonl"

GEN_MODEL = "nvidia:openai/gpt-oss-20b"
UPSTREAM_MODEL = "nvidia:openai/gpt-oss-20b"
JEV_MODEL = "jev-1.13.0"
JEV_COST_PER_CALL_MEASURED = 0.00012564
SMOKE_CASES = ["g001", "n001"]

OUTCOME_ANSWER = "ANSWER"
OUTCOME_ABSTENTION = "POLICY_ABSTENTION"
OUTCOME_OPERATIONAL = "OPERATIONAL_FAILURE"
POLICY_REASONS = {"jev_collective_abstain", "provenance_refusal", "out_of_scope"}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def pin_environment() -> None:
    os.environ["STAGE_INTENT_MODEL"] = UPSTREAM_MODEL
    os.environ["STAGE_QUERY_REWRITE_MODEL"] = UPSTREAM_MODEL
    os.environ["STAGE_DOC_GRADING_MODEL"] = UPSTREAM_MODEL
    os.environ["STAGE_REFINEMENT_MODEL"] = UPSTREAM_MODEL
    os.environ["STAGE_FINAL_MODEL"] = GEN_MODEL
    os.environ["KSTATE_STAGE_CACHE"] = "0"
    os.environ["KSTATE_PROVIDER_RPM"] = "nvidia=40"
    os.environ["JEV_MODEL"] = JEV_MODEL
    os.environ.setdefault("KSTATE_JEV_NOUL_THRESHOLD", "0.20")
    os.environ.pop("MAX_STAGE_TOKENS", None)


def load_cases() -> List[Dict[str, Any]]:
    payload = json.loads(CONTEXTS.read_text(encoding="utf-8"))
    cases = payload["cases"]
    assert len(cases) == 56, f"expected the 56-case cohort, got {len(cases)}"
    canon = {q["id"]: q["answerability"].lower() for q in json.loads(
        (ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))["questions"]}
    for c in cases:
        frozen = c["truth"].lower()
        assert frozen in ("answerable", "unanswerable"), c
        c["truth_frozen"] = frozen
        # Canonical truth where books_v2 defines it (g059 = answerable after the
        # Option A decision); the authored negatives n001-n006 keep the frozen
        # UNANSWERABLE label. Same effective-truth rule as gate_step5_paired.
        c["truth"] = canon.get(c["case_id"], frozen)
    return cases


def classify(state: Dict[str, Any], error: str) -> str:
    if error:
        return OUTCOME_OPERATIONAL
    reason = str(state.get("reason") or "")
    answer = str(state.get("answer") or "")
    if reason in POLICY_REASONS:
        return OUTCOME_ABSTENTION
    if state.get("answer_valid", True) is False:
        return OUTCOME_OPERATIONAL
    if not answer.strip():
        return OUTCOME_OPERATIONAL
    return OUTCOME_ANSWER


async def run_one(app_mod, case: Dict[str, Any], arm: str) -> Dict[str, Any]:
    """One case, one arm, through the real compiled graph."""
    os.environ["KSTATE_JEV_GATE"] = "1" if arm == "gate" else "0"
    graph_mod = app_mod
    rec: Dict[str, Any] = {"arm": arm, "case_id": case["case_id"], "question": case["question"],
                           "truth": case["truth"].lower()}
    t0 = time.perf_counter()
    error = ""
    try:
        state = await graph_mod.app.ainvoke(
            graph_mod.build_initial_state(case["question"]), config={"recursion_limit": 60})
    except Exception as exc:  # a live stage failed; record, never abort the run
        state = {}
        error = f"{type(exc).__name__}: {exc}"
    rec["latency_s"] = round(time.perf_counter() - t0, 2)
    rec["error"] = error
    ctx = str(state.get("refined_context") or "")
    rec["context_sha256"] = sha256_text(ctx)
    rec["context_chars"] = len(ctx)
    rec["n_good_docs"] = len(state.get("good_docs") or [])
    rec["n_retrieved"] = len(state.get("docs") or [])
    rec["retrieval_route"] = state.get("retrieval_route") or ""
    rec["query_type"] = state.get("query_type") or ""
    rec["domain"] = state.get("domain") or ""
    rec["reason"] = state.get("reason") or ""
    rec["verdict"] = state.get("verdict") or ""
    rec["gate_noul"] = state.get("gate_noul")
    rec["gate_state_sha256"] = state.get("gate_state_sha256")
    rec["agentic_turns"] = state.get("agentic_turns")
    answer = str(state.get("answer") or "")
    rec["answer"] = answer
    rec["answer_sha256"] = sha256_text(answer)
    rec["answer_valid_final"] = state.get("answer_valid", True)
    rec["outcome"] = classify(state, error)
    rec["generation_calls"] = 1 if (rec["outcome"] == OUTCOME_ANSWER or
                                    rec["reason"] == "jev_gate_operational_error") else 0
    return rec


def corner_stats(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    counts = Counter(r["outcome"] for r in rows)
    return {"population": f"{label}_canonical", "n": len(rows),
            "answer": counts.get(OUTCOME_ANSWER, 0),
            "policy_abstention": counts.get(OUTCOME_ABSTENTION, 0),
            "operational_failure": counts.get(OUTCOME_OPERATIONAL, 0)}


def build_report(rows: List[Dict[str, Any]], wall_s: float) -> Dict[str, Any]:
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in ("baseline", "gate")}
    paired = {r["case_id"]: {} for r in rows}
    for r in rows:
        paired[r["case_id"]][r["arm"]] = r

    ctx_mismatch = [cid for cid, arms in paired.items()
                    if arms.get("baseline") and arms.get("gate")
                    and arms["baseline"]["context_sha256"] != arms["gate"]["context_sha256"]]

    transitions = Counter()
    false_abstains, false_accepts, gate_ops, baseline_ops = [], [], [], []
    for cid, arms in paired.items():
        b, g = arms.get("baseline"), arms.get("gate")
        if not b or not g:
            continue
        transitions[(b["outcome"], g["outcome"])] += 1
        truth = b["truth"]
        if truth == "answerable" and g["outcome"] == OUTCOME_ABSTENTION:
            false_abstains.append(cid)
        if truth == "unanswerable" and g["outcome"] == OUTCOME_ANSWER:
            false_accepts.append(cid)
        if g["outcome"] == OUTCOME_OPERATIONAL:
            gate_ops.append(cid)
        if b["outcome"] == OUTCOME_OPERATIONAL:
            baseline_ops.append(cid)

    reasons = Counter(r["reason"] for r in by_arm["gate"] if r["reason"])
    gate_invocations = len(by_arm["gate"])
    return {
        "created": DATE,
        "label": ("live-retrieval integration evaluation of the wired graph path; "
                  "upstream stages pinned to nvidia:openai/gpt-oss-20b because the "
                  "aicredits key is 401 (halted 2026-10-04). NOT directly comparable "
                  "to the 4o-mini production baselines; the frozen-context run "
                  "(f28ec38) remains the identity-checked measurement."),
        "git_head": git_head(),
        "provenance": {
            "generator": {"model": GEN_MODEL, "stage": "FINAL", "stage_cache": False},
            "upstream": {"intent": UPSTREAM_MODEL, "query_rewrite": UPSTREAM_MODEL,
                         "doc_grading": UPSTREAM_MODEL, "refinement": UPSTREAM_MODEL,
                         "refine_enabled": False, "note": "deterministic refine join"},
            "gate": {"model": JEV_MODEL, "threshold": os.environ.get("KSTATE_JEV_NOUL_THRESHOLD"),
                     "cost_per_call_usd_measured": JEV_COST_PER_CALL_MEASURED},
            "pacing": os.environ.get("KSTATE_PROVIDER_RPM"),
            "domain_scope": "shipped default (P(OUT_OF_SCOPE) threshold); live",
            "aicredits_probe": "HTTP 401 on 2026-10-16; all stages re-pinned",
            "arms": {"order_per_case": ["baseline", "gate"], "same_process": True,
                     "same_generator_both_arms": True},
        },
        "wall_clock_s": round(wall_s, 1),
        "paired_determinism": {
            "context_sha_mismatches": ctx_mismatch,
            "n_matched": len(paired) - len(ctx_mismatch),
            "note": "upstream context sha256 must match across arms; mismatches are "
                    "a live-nondeterminism finding, reported not averaged",
        },
        "outcomes": {
            "separated": [OUTCOME_ANSWER, OUTCOME_ABSTENTION, OUTCOME_OPERATIONAL],
            "operational_is_never_an_abstention": True,
            "gate_policy_reasons_seen": dict(reasons),
        },
        "corners": {
            "answerable": {a: corner_stats([r for r in by_arm[a] if r["truth"] == "answerable"],
                                           "answerable") for a in by_arm},
            "unanswerable": {a: corner_stats([r for r in by_arm[a] if r["truth"] == "unanswerable"],
                                             "unanswerable") for a in by_arm},
        },
        "paired_transitions": {f"{k[0]} -> {k[1]}": v for k, v in sorted(transitions.items())},
        "false_abstains": false_abstains,
        "false_accepts": false_accepts,
        "gate_operational": gate_ops,
        "baseline_operational": baseline_ops,
        "calls": {
            "gate_jev": gate_invocations,
            "gate_jev_cost_usd_est": round(gate_invocations * JEV_COST_PER_CALL_MEASURED, 6),
            "generation_baseline": sum(1 for r in by_arm["baseline"] if r["generation_calls"]),
            "generation_gate": sum(1 for r in by_arm["gate"] if r["generation_calls"]),
        },
        "unresolved_issues": [
            "A2 denominator item carried from Step 2: per_fact_min 48/49 (49/56 evaluable) "
            "vs collective_noul 55/56 (56/56 evaluable); never quote one volume's rate "
            "against the other's denominator.",
            "Live-vs-frozen: this run's contexts are re-retrieved, not the frozen k=12 set; "
            "neither this run nor the frozen run certifies A3/A4 - the dev set cannot "
            "(12 negatives bound A4 at ~21% even at zero errors).",
        ],
        "per_case": rows,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "smoke", "run"], default="check")
    ap.add_argument("--yes", action="store_true", help="required for smoke/run")
    args = ap.parse_args()

    cases = load_cases()
    answerable = [c for c in cases if c["truth"] == "answerable"]
    unanswerable = [c for c in cases if c["truth"] == "unanswerable"]
    print(f"cases: {len(cases)} ({len(answerable)} answerable, {len(unanswerable)} unanswerable)")

    if args.mode == "check":
        print("plan: both arms via the compiled graph, baseline first, one process")
        print(f"pins: upstream={UPSTREAM_MODEL} final={GEN_MODEL} gate={JEV_MODEL} "
              f"cache=0 refine=shipped(0) recursion_limit=60")
        print(f"would issue: {len(cases) * 2} graph invocations "
              f"(gate jev calls <= {len(cases)}, ~${len(cases) * JEV_COST_PER_CALL_MEASURED:.4f}); "
              "NIM free tier")
        return

    if not args.yes:
        raise SystemExit("live modes make API calls; pass --yes")
    pin_environment()
    import graph  # noqa: F401 - after pins; loads embeddings + FAISS locally

    selected = [c for c in cases if c["case_id"] in SMOKE_CASES] if args.mode == "smoke" else cases
    rows: List[Dict[str, Any]] = []
    cases_fh = None
    if args.mode == "run":
        cases_fh = CASES_LOG.open("w", encoding="utf-8")
    aborted = ""
    t0 = time.perf_counter()
    try:
        for n, case in enumerate(selected, 1):
            for arm in ("baseline", "gate"):
                rec = await run_one(graph, case, arm)
                rows.append(rec)
                if cases_fh:
                    cases_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cases_fh.flush()
                print(f"[{n}/{len(selected)}] {case['case_id']:5} {case['truth'][:8]:8} {arm:8} "
                      f"{rec['outcome']:19} reason={rec['reason'] or '-':24} "
                      f"ctx={rec['context_chars']:6} docs={rec['n_good_docs']:3} "
                      f"noul={rec['gate_noul'] if rec['gate_noul'] is not None else '-':6} "
                      f"t={rec['latency_s']:6.1f}s", flush=True)
    except BaseException as exc:
        aborted = f"{type(exc).__name__}: {exc}"
        print(f"\nABORTED after {len(rows)} rows: {aborted}", flush=True)
        traceback.print_exc()
    finally:
        if cases_fh:
            cases_fh.close()
    wall = time.perf_counter() - t0

    if args.mode == "smoke":
        with SMOKE_LOG.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"smoke wrote {SMOKE_LOG.name}")
        return

    report = build_report(rows, wall)
    if aborted or len(rows) < len(selected) * 2:
        report["partial"] = True
        report["aborted_at_row"] = len(rows)
        report["abort_error"] = aborted or "loop exited early"
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n--- live paired summary (canonical 44/12) ---")
    for arm in ("baseline", "gate"):
        c = report["corners"]
        print(f"  {arm:8} answerable: {c['answerable'][arm]['answer']}/{c['answerable'][arm]['n']} answer | "
              f"unanswerable: {c['unanswerable'][arm]['policy_abstention']}/{c['unanswerable'][arm]['n']} abstain")
    print(f"  context sha mismatches: {len(report['paired_determinism']['context_sha_mismatches'])}")
    print(f"  false abstains: {len(report['false_abstains'])}/44 {report['false_abstains']}")
    print(f"  false accepts : {len(report['false_accepts'])}/12 {report['false_accepts']}")
    print(f"  gate operational: {len(report['gate_operational'])}/56 {report['gate_operational']}")
    print(f"  calls: {report['calls']}")
    if report.get("partial"):
        print(f"WARNING: PARTIAL report - aborted at row {report['aborted_at_row']}: {report['abort_error']}")
    print(f"wrote {REPORT.name}")


if __name__ == "__main__":
    asyncio.run(main())
