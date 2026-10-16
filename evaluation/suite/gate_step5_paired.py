"""Step 5 paired evaluation: the wired composed gate vs its own baseline.

Design (frozen before any call is made):
  * 56 frozen contexts from gate_repro_contexts.json (2026-10-12, k=12, sha256-
    verified). This is a FROZEN-CONTEXT INTEGRATION EVALUATION of the wired
    graph path refine->answerability_gate->generate; it is NOT a complete live
    retrieval/refinement evaluation. Both arms see byte-identical input.
  * Both arms run in the SAME process, per case back-to-back, baseline first:
    KSTATE_JEV_GATE=0 then KSTATE_JEV_GATE=1. Same generator for both arms:
    nvidia:openai/gpt-oss-20b (NIM), temperature 0.0, reasoning_effort=low,
    max_tokens=2048, client max_retries=0, KSTATE_STAGE_CACHE=0 (no cached
    replays), provider pacing nvidia=30 RPM. The generator matches the
    2026-10 frozen [NIM-generator] configuration, but the frozen-context
    limitation still governs comparisons with historical live runs.
  * Outcomes are separated: ANSWER / POLICY_ABSTENTION (reason=jev_collective_
    abstain, answer_valid=True) / OPERATIONAL_FAILURE (gate unreachable, or
    generation exception/empty). An operational failure is NEVER an abstention.
  * Instrument identity: for every case the gate's state_sha256 must equal the
    Step 2 log's state_sha256 for that case (same state renderer over the same
    frozen context), and the recomputed context sha256 must equal both the
    stored sha and the Step 2 log's context_sha256. Any drift aborts the run.
  * Every live call is appended to a JSONL log (created once, then append-only).
    No silent retries: the router pins max_retries=0; the gate records the jev
    adapter's attempt count and final HTTP status in each decision.

Modes:
  check   offline: verify contexts, Step 2 log identity, pins. No API calls.
  smoke   3 cases x 2 arms (g001 clean, g062 known refusal, n001 known false
          accept). Writes only the smoke log. Needs --yes.
  run     the full 56 x 2. Writes the report + append-only calls log. Needs --yes.

Run:
  .venv/Scripts/python.exe evaluation/suite/gate_step5_paired.py --mode check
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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
CONTEXTS = RESULTS / "gate_repro_contexts.json"
STEP2_LOG = RESULTS / "jev_gate_step2_2026-10-12.calls.jsonl"
DATE = "2026-10-16"
REPORT = RESULTS / f"composed_gate_step5_{DATE}.json"
CALLS_LOG = RESULTS / f"composed_gate_step5_{DATE}.calls.jsonl"
SMOKE_LOG = RESULTS / f"composed_gate_step5_{DATE}.smoke.calls.jsonl"

GEN_MODEL = "nvidia:openai/gpt-oss-20b"
GEN_MAX_TOKENS = 2048
JEV_MODEL = "jev-1.13.0"
JEV_COST_PER_CALL_MEASURED = 0.00012564  # Step 2 log mean, for accounting only
SMOKE_CASES = ["g001", "g062", "n001"]

GENERATION_FALLBACK_TEXT = "Generation error fallback channel triggered."

OUTCOME_ANSWER = "ANSWER"
OUTCOME_ABSTENTION = "POLICY_ABSTENTION"
OUTCOME_OPERATIONAL = "OPERATIONAL_FAILURE"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def load_contexts() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    payload = json.loads(CONTEXTS.read_text(encoding="utf-8"))
    contexts = payload["contexts"]
    cases = payload["cases"]
    for cid, v in contexts.items():
        if sha256_bytes(v["text"].encode("utf-8")) != v["sha256"]:
            raise SystemExit(f"{cid}: stored text does not match its own sha256")
    print(f"contexts OK: {len(contexts)} stored, all self-hashed")
    return contexts, cases


def load_step2_identity() -> Dict[str, Dict[str, str]]:
    """Per-case state_sha256 / context_sha256 from the Step 2 measurement log."""
    ident: Dict[str, Dict[str, str]] = {}
    with STEP2_LOG.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            cid = row["case_id"]
            got = {"state_sha256": row["state_sha256"], "context_sha256": row["context_sha256"]}
            if cid in ident and ident[cid] != got:
                raise SystemExit(f"{cid}: Step 2 log state/context sha varies across reps; "
                                 "the instrument identity claim cannot be made")
            ident[cid] = got
    print(f"Step 2 identity OK: {len(ident)} cases, stable across reps")
    return ident


def canonical_truth() -> Dict[str, str]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return {q["id"]: q["answerability"] for q in data["questions"]}


def pin_environment() -> None:
    """Pin BOTH arms' generator + gate before graph is imported."""
    os.environ["STAGE_FINAL_MODEL"] = GEN_MODEL
    os.environ["KSTATE_STAGE_CACHE"] = "0"
    os.environ["KSTATE_PROVIDER_RPM"] = "nvidia=30"
    os.environ["JEV_MODEL"] = JEV_MODEL
    os.environ.setdefault("KSTATE_JEV_NOUL_THRESHOLD", "0.20")


def prompt_hash(graph_mod, style: str) -> str:
    tmpl = graph_mod.ANSWER_PROMPTS.get(style)
    if tmpl is None:
        return ""
    msgs = tmpl.format_prompt(question="Q", refined_context="C").to_messages()
    flat = "\n".join(f"{m.type}:{m.content}" for m in msgs)
    return sha256_bytes(flat.encode("utf-8"))


def classify(gate_out: Dict[str, Any], gen_out: Optional[Dict[str, Any]]) -> str:
    if gate_out.get("reason") == "jev_collective_abstain":
        return OUTCOME_ABSTENTION
    if gate_out.get("answer_valid", True) is False:
        return OUTCOME_OPERATIONAL
    if gen_out is None:
        return OUTCOME_OPERATIONAL
    answer = str(gen_out.get("answer", ""))
    if gen_out.get("answer_valid", True) is False or answer.strip() == GENERATION_FALLBACK_TEXT:
        return OUTCOME_OPERATIONAL
    if not answer.strip():
        return OUTCOME_OPERATIONAL
    return OUTCOME_ANSWER


def terminating_stage(gate_out: Dict[str, Any], outcome: str, gen_attempted: bool) -> str:
    if outcome == OUTCOME_ABSTENTION:
        return "refuse"
    if not gen_attempted:
        return "answerability_gate"
    if gate_out.get("reason") == "jev_gate_operational_error":
        return "generate (after gate operational failure)"
    if outcome == OUTCOME_OPERATIONAL:
        return "generate (error fallback)"
    return "generate"


async def run_one(graph_mod, case: Dict[str, Any], context: Dict[str, Any],
                  arm: str) -> Dict[str, Any]:
    """One case, one arm. Toggles the flag, runs gate -> (maybe) generate."""
    assert arm in ("baseline", "gate")
    os.environ["KSTATE_JEV_GATE"] = "1" if arm == "gate" else "0"
    state: Dict[str, Any] = {
        "case_id": case["case_id"],
        "question": case["question"],
        "refined_context": context["text"],
    }
    rec: Dict[str, Any] = {"arm": arm, "case_id": case["case_id"], "live_calls": []}

    t0 = time.perf_counter()
    gate_out = await graph_mod.answerability_gate(state)
    rec["gate_latency_s"] = round(time.perf_counter() - t0, 3)
    route = graph_mod.route_after_answerability_gate(gate_out)
    rec["reason"] = gate_out.get("reason")
    rec["answer_valid"] = gate_out.get("answer_valid", True)
    rec["gate_noul"] = gate_out.get("gate_noul")
    rec["gate_state_sha256"] = gate_out.get("gate_state_sha256")
    rec["gate_verdict"] = gate_out.get("verdict")
    rec["gate_detail"] = gate_out.get("gate_detail")
    if arm == "gate":
        rec["live_calls"].append({
            "call": "gate", "case_id": case["case_id"], "arm": arm,
            "decision": ("ABSTAIN" if route == "refuse" else
                         ("OPERATIONAL" if gate_out.get("answer_valid", True) is False
                          else "PASS")),
            "jev_noul": rec["gate_noul"], "reason": rec["reason"],
            "state_sha256": rec["gate_state_sha256"],
            "detail": rec["gate_detail"],
            "latency_s": rec["gate_latency_s"],
        })

    gen_out: Optional[Dict[str, Any]] = None
    rec["generation_calls"] = 0
    if route == "generate":
        rec["generation_calls"] = 1
        t1 = time.perf_counter()
        gen_out = await graph_mod.generate(gate_out, {})
        rec["generate_latency_s"] = round(time.perf_counter() - t1, 3)
        answer = str(gen_out.get("answer", ""))
        rec["answer"] = answer
        rec["answer_sha256"] = sha256_bytes(answer.encode("utf-8"))
        rec["answer_valid_final"] = gen_out.get("answer_valid", True)
        rec["live_calls"].append({
            "call": "generate", "case_id": case["case_id"], "arm": arm,
            "model": GEN_MODEL, "latency_s": rec["generate_latency_s"],
            "answer_sha256": rec["answer_sha256"],
            "answer_valid": gen_out.get("answer_valid", True),
            "error": (GENERATION_FALLBACK_TEXT if answer.strip() == GENERATION_FALLBACK_TEXT
                      else ("" if answer.strip() else "empty_answer")),
        })
    else:
        rec["answer"] = gate_out.get("answer", "")
        rec["answer_sha256"] = sha256_bytes(str(rec["answer"]).encode("utf-8"))
        rec["answer_valid_final"] = gate_out.get("answer_valid", True)
        rec["generate_latency_s"] = None

    rec["outcome"] = classify(gate_out, gen_out)
    rec["terminating_stage"] = terminating_stage(gate_out, rec["outcome"], route == "generate")
    rec["total_latency_s"] = round(rec["gate_latency_s"] + (rec["generate_latency_s"] or 0.0), 3)
    return rec


def append_calls(path: Path, recs: List[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def corner_stats(rows: List[Dict[str, Any]], truth_ids: set, truth_label: str) -> Dict[str, Any]:
    """Exact numerators/denominators for one arm over one corner."""
    sub = [r for r in rows if r["case_id"] in truth_ids]
    counts = Counter(r["outcome"] for r in sub)
    return {
        "population": truth_label,
        "n": len(sub),
        "answer": counts.get(OUTCOME_ANSWER, 0),
        "policy_abstention": counts.get(OUTCOME_ABSTENTION, 0),
        "operational_failure": counts.get(OUTCOME_OPERATIONAL, 0),
    }


def build_report(rows: List[Dict[str, Any]], cases: List[Dict[str, Any]],
                 contexts: Dict[str, Dict[str, Any]], graph_mod,
                 truth_canon: Dict[str, str], style: str,
                 ident: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    case_meta = {c["case_id"]: c for c in cases}
    answerable_frozen = {c["case_id"] for c in cases if c["truth"] == "ANSWERABLE"}
    unanswerable_frozen = {c["case_id"] for c in cases if c["truth"] == "UNANSWERABLE"}
    answerable_canon = {cid for cid, t in truth_canon.items() if t == "answerable"} & set(case_meta)
    unanswerable_canon = set(case_meta) - answerable_canon

    by_arm = {"baseline": [r for r in rows if r["arm"] == "baseline"],
              "gate": [r for r in rows if r["arm"] == "gate"]}

    curves: Dict[str, Any] = {}
    for arm in ("baseline", "gate"):
        curves[arm] = {
            "frozen_corner_43_13": {
                "answerable": corner_stats(by_arm[arm], answerable_frozen, "answerable"),
                "unanswerable": corner_stats(by_arm[arm], unanswerable_frozen, "unanswerable"),
            },
            "canonical_corner_44_12": {
                "answerable": corner_stats(by_arm[arm], answerable_canon, "answerable"),
                "unanswerable": corner_stats(by_arm[arm], unanswerable_canon, "unanswerable"),
            },
        }

    paired = {r["case_id"]: {} for r in rows}
    for r in rows:
        paired[r["case_id"]][r["arm"]] = r

    def effective_truth(cid: str) -> str:
        """Canonical truth where books_v2 defines it; the authored negatives
        n001-n006 live outside books_v2 (gate_repro_negatives_n001_n006.json)
        and carry the frozen UNANSWERABLE label. Never default a label: a
        missing id must resolve through a stated rule, not silently skip."""
        t = truth_canon.get(cid)
        if t is None:
            assert cid in case_meta, f"{cid}: no truth in books_v2 and not a frozen case"
            t = str(case_meta[cid]["truth"]).lower()
            assert t in ("answerable", "unanswerable"), f"{cid}: unusable truth {t!r}"
        return t

    transitions = Counter()
    false_abstains, false_accepts, gate_operational, baseline_operational = [], [], [], []
    for cid, arms in paired.items():
        b, g = arms.get("baseline"), arms.get("gate")
        if not b or not g:
            continue
        transitions[(b["outcome"], g["outcome"])] += 1
        truth = effective_truth(cid)
        if truth == "answerable" and g["outcome"] == OUTCOME_ABSTENTION:
            false_abstains.append(cid)
        if truth == "unanswerable" and g["outcome"] == OUTCOME_ANSWER:
            false_accepts.append(cid)
        if g["outcome"] == OUTCOME_OPERATIONAL:
            gate_operational.append(cid)
        if b["outcome"] == OUTCOME_OPERATIONAL:
            baseline_operational.append(cid)

    totals = {
        "baseline_generation_calls": sum(r["generation_calls"] for r in by_arm["baseline"]),
        "gate_generation_calls": sum(r["generation_calls"] for r in by_arm["gate"]),
        "gate_jev_calls": len(by_arm["gate"]),
        "baseline_jev_calls": 0,
        "gate_jev_cost_estimate_usd": round(len(by_arm["gate"]) * JEV_COST_PER_CALL_MEASURED, 6),
    }

    gate_rows = [r for r in rows if r["arm"] == "gate"]
    hashed = [r for r in gate_rows if r["gate_state_sha256"] is not None]
    unmatched = [r["case_id"] for r in hashed
                 if r["gate_state_sha256"] != ident[r["case_id"]]["state_sha256"]]
    operational_ids = [r["case_id"] for r in gate_rows if r["gate_state_sha256"] is None]

    return {
        "created": datetime.now(timezone.utc).isoformat(),
        "cell": "Step 5 - paired composed-gate evaluation on frozen contexts",
        "label": ("frozen-context integration evaluation of the wired graph path; "
                  "NOT a complete live retrieval/refinement evaluation. Generator = "
                  "NIM gpt-oss-20b (same configuration as the 2026-10 [NIM-generator] "
                  "frozen runs); cross-experiment comparisons inherit this label."),
        "provenance": {
            "harness_sha256": sha256_file(Path(__file__)),
            "git_head": git_head(),
            "contexts_file_sha256": sha256_file(CONTEXTS),
            "step2_log_sha256": sha256_file(STEP2_LOG),
            "dataset_sha256": sha256_file(DATASET),
            "generator": {
                "model": GEN_MODEL, "temperature": 0.0, "reasoning_effort": "low",
                "max_tokens": GEN_MAX_TOKENS, "client_max_retries": 0,
                "stage_cache": "0", "provider_rpm": "nvidia=30",
                "prompt_style": style, "prompt_sha256": prompt_hash(graph_mod, style),
                "seed": "none (temperature 0.0; NIM has no seed parameter)",
                "note": ("router fallback: single pinned permutation (one model, one key); "
                         "on transient errors the router may re-attempt the SAME model "
                         "(max 2) before surfacing the error - identical policy both arms"),
            },
            "gate": {"model": JEV_MODEL,
                     "threshold": os.environ.get("KSTATE_JEV_NOUL_THRESHOLD", "0.20"),
                     "state_renderer": "evidence_gate._collective_state",
                     "attempts_recorded_in_decision": True},
            "arms": {"order_per_case": ["baseline", "gate"], "same_process": True,
                     "env_flag": "KSTATE_JEV_GATE=0 baseline first, then =1"},
        },
        "instrument_identity": {
            "checked": "gate state_sha256 == Step 2 log state_sha256 for every case with "
                       "a gate decision; recomputed context sha == stored sha == "
                       "Step 2 context_sha256",
            "result": (f"exact for {len(hashed)}/{len(gate_rows)} cases"
                       if not operational_ids else
                       f"exact for {len(hashed)}/{len(gate_rows)} cases with a decision; "
                       f"no hash applicable for operational cases {operational_ids}"),
            "unmatched": unmatched,
        },
        "outcomes": {"separated": [OUTCOME_ANSWER, OUTCOME_ABSTENTION, OUTCOME_OPERATIONAL],
                     "operational_is_never_an_abstention": True,
                     "truth_labels": ("books_v2 answerability for g-cases; the authored "
                                      "negatives n001-n006 live outside books_v2 and carry "
                                      "the frozen UNANSWERABLE label")},
        "totals": totals,
        "curves": curves,
        "paired_transitions": {f"{a} -> {b}": n for (a, b), n in sorted(transitions.items())},
        "false_abstains_canonical": false_abstains,
        "false_accepts_canonical": false_accepts,
        "gate_operational_cases": gate_operational,
        "baseline_operational_cases": baseline_operational,
        "per_case": [
            {k: v for k, v in r.items() if k != "live_calls"} for r in rows
        ],
        "unresolved_issues": [
            ("Step 2 A2 comparability: per_fact_min A2 = 48/49 = 0.9796 is defined on "
             "49/56 cases (7 structurally unevaluable: g059, n001-n006), while "
             "collective_noul A2 = 55/56 = 0.9821 is defined on all 56. The two A2s rest "
             "on different denominators and are not directly comparable; recorded, not inherited."),
            ("Frozen contexts are the 2026-10-12 retrieval outputs; a live retrieval + "
             "refine pass is not exercised here, so no claim is made about end-to-end "
             "pipeline behaviour under current retrieval."),
        ],
        "limitation": ("Frozen-context integration evaluation with live gate + generator "
                       "calls. Engineering integration measurement, not certification; "
                       "independent human context-level annotation remains unvalidated."),
    }


async def main_async(args: argparse.Namespace) -> int:
    pin_environment()
    contexts, cases = load_contexts()
    ident = load_step2_identity()
    truth_canon = canonical_truth()

    import graph as graph_mod  # noqa: E402 - after env pins
    import config as config_mod
    style = getattr(config_mod.config, "final_prompt_style", "enumerate")

    print(f"generator pin: {os.environ['STAGE_FINAL_MODEL']} | stage_cache="
          f"{os.environ['KSTATE_STAGE_CACHE']} | prompt style={style}")

    selected = ([c for c in cases if c["case_id"] in SMOKE_CASES]
                if args.mode == "smoke" else cases)

    if args.mode == "check":
        drift_ctx = [c["case_id"] for c in selected
                     if contexts[c["case_id"]]["sha256"] != ident[c["case_id"]]["context_sha256"]]
        assert not drift_ctx, f"context sha drift vs Step 2 log: {drift_ctx}"
        from evidence_gate import _collective_state
        drift_state = []
        for c in selected:
            want = ident[c["case_id"]]["state_sha256"]
            got = sha256_bytes(_collective_state(
                c["question"], contexts[c["case_id"]]["text"]).encode("utf-8"))
            if got != want:
                drift_state.append(c["case_id"])
        assert not drift_state, f"state renderer drift vs Step 2 log: {drift_state}"
        print(f"identity check OK for {len(selected)} cases: context sha + state renderer "
              "byte-identical to the Step 2 measurement. 0 API calls.")
        return 0

    if not args.yes:
        planned_gate = len(selected)
        print(f"planned live calls: ~{planned_gate} jev gate calls (+ up to "
              f"{2 * len(selected)} NIM generation calls). Re-run with --yes to fire.")
        return 2

    rows: List[Dict[str, Any]] = []
    for c in selected:
        cid = c["case_id"]
        ctx = contexts[cid]
        assert sha256_bytes(ctx["text"].encode("utf-8")) == ctx["sha256"]
        assert ctx["sha256"] == ident[cid]["context_sha256"], f"{cid}: context drift"
        for arm in ("baseline", "gate"):
            rec = await run_one(graph_mod, c, ctx, arm)
            if arm == "gate":
                if rec["gate_state_sha256"] is None:
                    print(f"    [warn] {cid}: gate returned no decision (operational) - "
                          "recorded as OPERATIONAL_FAILURE, identity check not applicable")
                elif rec["gate_state_sha256"] != ident[cid]["state_sha256"]:
                    raise SystemExit(
                        f"INSTRUMENT DRIFT: {cid} gate state_sha256 "
                        f"{rec['gate_state_sha256']} != Step 2 "
                        f"{ident[cid]['state_sha256']}. Aborting before writing.")
            append_calls(SMOKE_LOG if args.mode == "smoke" else CALLS_LOG, rec["live_calls"])
            rows.append(rec)
            flag = {"ANSWER": "ans ", "POLICY_ABSTENTION": "ABS ",
                    "OPERATIONAL_FAILURE": "OPS "}[rec["outcome"]]
            print(f"[{args.mode}] {cid:>5} {c['truth'][:6]:<6} {arm:<8} {flag}"
                  f" noul={rec.get('gate_noul')} gen={rec['generation_calls']} "
                  f"t={rec['total_latency_s']}s")

    if args.mode == "smoke":
        print("smoke done (no report written)")
        return 0

    report = build_report(rows, cases, contexts, graph_mod, truth_canon, style, ident)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.name}")

    print("\n--- paired summary (canonical corner 44/12) ---")
    for arm in ("baseline", "gate"):
        c_ans = report["curves"][arm]["canonical_corner_44_12"]["answerable"]
        c_un = report["curves"][arm]["canonical_corner_44_12"]["unanswerable"]
        print(f"  {arm:<8} answerable: answer {c_ans['answer']}/{c_ans['n']} "
              f"| abstain {c_ans['policy_abstention']}/{c_ans['n']} "
              f"| ops {c_ans['operational_failure']}/{c_ans['n']}   "
              f"unanswerable: answer {c_un['answer']}/{c_un['n']} "
              f"| abstain {c_un['policy_abstention']}/{c_un['n']} "
              f"| ops {c_un['operational_failure']}/{c_un['n']}")
    fb = report["false_abstains_canonical"]
    fa = report["false_accepts_canonical"]
    print(f"  false abstains (answerable refused): {len(fb)}/44 {fb}")
    print(f"  false accepts (unanswerable answered): {len(fa)}/12 {fa}")
    print(f"  gate operational: {len(report['gate_operational_cases'])}/56 "
          f"{report['gate_operational_cases']}")
    print(f"  total calls: gate jev {report['totals']['gate_jev_calls']} "
          f"(~${report['totals']['gate_jev_cost_estimate_usd']}), "
          f"generation baseline {report['totals']['baseline_generation_calls']} + "
          f"gate {report['totals']['gate_generation_calls']} (NIM, free tier)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "smoke", "run"], required=True)
    ap.add_argument("--yes", action="store_true", help="confirm live API calls")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
