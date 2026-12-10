"""CRAG evaluator diagnostic: is the doc-grading stage ('eval_each_doc') good
enough to drive a corrective web trigger?

PRE-REGISTERED DESIGN - written before any result of this run was inspected.

Question. The shipped graph grades retrieved chunks (`eval_each_doc_node`,
graph.py:863 -> verdict CORRECT / AMBIGUOUS / INCORRECT) and routes every
non-CORRECT verdict to `rewrite_query -> web_search -> refine` - a CRAG-style
corrective loop. Two properties decide whether that design can work:
  P1 does the grader return the SAME verdict across identical trials?
  P2 does it ever say CORRECT when the graded evidence cannot answer (silent
     wrong-local: no correction fires exactly when one is needed)?
  P3 how often does it fire the web leg when the local evidence was sufficient?
  P4 what does it say about corpus-absent probes (6 dataset negatives)?

Instrument. `eval_each_doc_node` EXACTLY as shipped: same prompt
(`doc_eval_prompt`), same model pin (`nvidia:openai/gpt-oss-20b`, temperature
0.0, max_tokens 2048), same thresholds (lower 0.1 / upper 0.7), same truncation
(`doc_grade_top_n` 12, `doc_grade_char_budget` 22000). Retrieval is the shipped
`hybrid_search` at the production default (`hybrid_candidates` 60). Contexts are
retrieved ONCE, frozen with sha256, and re-verified byte-identical on every
invocation; `KSTATE_STAGE_CACHE=0` (a cached trial is not an independent trial;
cache hits are asserted zero after the run).

Population (asserted, not assumed). All 50 books_v2 cases: 44 answerable + 6
corpus-absent unanswerables. Context-sufficiency label per answerable case is a
DETERMINISTIC predicate over the graded docs: a required fact is covered iff any
of its anchor `chunk_position`s is in the graded set; case label = FULL (all
facts covered) / PARTIAL (some) / NONE (none). This is a position-set predicate
(the `retrieval_metrics_k12.py` convention), not a reading of the graded text.
Denominators are printed beside every rate.

K. 3 trials per case, 150 planned calls, every row appended to JSONL including
retries and operational failures (a blank/unparseable grade is an operational
failure, never a verdict).

Pre-registered decision rules (before results):
  P1 STABILITY  - unfit as a routing switch if verdict-identical across 3/3
                  trials falls below 0.90 of cases.
  P2 SILENT     - unfit if the CORRECT-majority rate among NONE-answerables
                  exceeds 0.10 (they can never be answered locally).
  P3 OVER-TRIGGER - reported, no gate: it costs web latency, not correctness.
  P4 NEGATIVES  - count reported (n=6): any CORRECT-majority among corpus-absent
                  probes is a false local claim; under the books+web product
                  predicate any non-CORRECT is the DESIRED trigger instead.

None of these numbers certifies end-to-end CRAG quality; they gate whether the
evaluator is worth building the loop around (D3/D4 feed the web-yield side).

ROUND 2 (2026-10-20, written before any round-2 trial). Round 1 measured
stability 0.780 (< 0.90) and a 3/3 single-witness false-CORRECT on g077. The
verdict rule has been changed once (`graph._derive_doc_verdict`): CORRECT now
additionally requires two chunks in the prompt's DIRECT band (>= 0.85), or one
with blended confidence >= 0.9. Pre-registered expectations: (a) g077 must NOT
be CORRECT-majority; (b) stability should improve but may remain below 0.90 -
cases with >= 2 DIRECT chunks can still flap when the blend crosses the 0.7
boundary, and if that is the residual, the cause is per-call grader noise whose
only production fix is consensus over K calls (~3x stage cost, owner decision);
(c) over-trigger on FULL contexts may rise because single-witness cases demote
to AMBIGUOUS - reported, no gate. Same instrument, same frozen contexts, same
population, same K=3: the verdict rule is the only varied variable.

Run:
  .venv/Scripts/python.exe evaluation/suite/crag_evaluator_diagnostic.py --mode freeze
  ... --mode run --k 3
  ... --mode analyze
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Pin the stage model BEFORE importing graph (model_router binds at import).
os.environ.setdefault("STAGE_DOC_GRADING_MODEL", "nvidia:openai/gpt-oss-20b")
os.environ["KSTATE_STAGE_CACHE"] = "0"

RESULTS = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
FREEZE = RESULTS / "crag_diag_contexts_2026-10-18.json"
TAG = os.environ.get("CRAG_DIAG_TAG", "")
_SUFFIX = f".{TAG}" if TAG else ""
CALLS = RESULTS / f"crag_diag_2026-10-18{_SUFFIX}.calls.jsonl"
SUMMARY = RESULTS / f"crag_diag_2026-10-18{_SUFFIX}.summary.json"

MODEL = "nvidia:openai/gpt-oss-20b"
K_TRIALS = 3
WORKERS = 3
MAX_ATTEMPTS = 2  # across attempts [0..MAX_ATTEMPTS-1]
EXPECTED = (44, 6)

_lock = threading.Lock()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _graded_subset(docs, settings):
    """The EXACT truncation eval_each_doc_node performs (graph.py:876-884)."""
    budgeted, spent = [], 0
    for d in docs[: settings.doc_grade_top_n]:
        L = len(d.page_content)
        if budgeted and spent + L > settings.doc_grade_char_budget:
            break
        budgeted.append(d)
        spent += L
    return budgeted


def load_cases():
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    answerable = [q for q in data["questions"] if q.get("answerability") == "answerable"]
    negatives = [q for q in data["questions"] if q.get("answerability") != "answerable"]
    if (len(answerable), len(negatives)) != EXPECTED:
        raise SystemExit(
            f"population mismatch: got {len(answerable)}+{len(negatives)}, "
            f"pre-registered {EXPECTED[0]}+{EXPECTED[1]}"
        )
    return answerable, negatives


def build_freeze() -> dict:
    from config import config as settings
    from graph import all_chunks, doc_eval_prompt, hybrid_retriever
    from retrieval import get_doc_hash

    pos_by_hash = {get_doc_hash(d): i for i, d in enumerate(all_chunks)}
    answerable, negatives = load_cases()

    template_sha = sha256_text(
        json.dumps([repr(m) for m in doc_eval_prompt.messages], ensure_ascii=False)
    )

    cases = {}
    for q in answerable + negatives:
        qid, question = q["id"], q["question"]
        docs = hybrid_retriever.hybrid_search(question)
        if len(docs) != settings.hybrid_candidates:
            raise SystemExit(f"{qid}: retrieval returned {len(docs)}, expected {settings.hybrid_candidates}")
        graded = _graded_subset(docs, settings)

        positions = []
        for d in graded:
            pos = pos_by_hash.get(get_doc_hash(d))
            if pos is None:
                raise SystemExit(f"{qid}: a graded doc is not in all_chunks; cannot map to a position")
            positions.append(pos)

        chunks_payload = "\n\n".join(
            f"--- CHUNK INDEX {i} ---\n{d.page_content}" for i, d in enumerate(graded)
        )
        n_marked = chunks_payload.count("--- CHUNK INDEX ")
        if n_marked != len(graded):
            raise SystemExit(f"{qid}: payload marks {n_marked} chunks, graded {len(graded)}")

        facts = []
        for group in q.get("fact_anchors") or []:
            anchors = group.get("anchors") or []
            apos = {a["chunk_position"] for a in anchors}
            facts.append({
                "fact_id": group.get("fact_id") or group.get("id"),
                "covered": bool(apos & set(positions)),
            })
        n_fact = len(facts)
        n_cov = sum(1 for f in facts if f["covered"])
        if q.get("answerability") == "answerable":
            label = "FULL" if n_fact and n_cov == n_fact else ("PARTIAL" if n_cov else "NONE")
        else:
            label = "UNANSWERABLE"

        gold_pos = list(q.get("gold_chunk_pos") or [])
        cases[qid] = {
            "class": label,
            "n_facts_total": n_fact,
            "n_facts_covered": n_cov,
            "gold_chunk_pos": gold_pos,
            "gold_in_graded": sum(1 for p in gold_pos if p in positions),
            "graded_n": len(graded),
            "graded_positions": positions,
            "dataset_expected_verdict": q.get("expected_verdict"),
            "chunks_payload_sha256": sha256_text(chunks_payload),
            "question_sha256": sha256_text(question),
        }

    frozen = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "crag-evaluator-diagnostic-v1 (pre-registered in module docstring)",
        "model": MODEL,
        "temperature": 0.0,
        "max_stage_tokens": 2048,
        "lower_th": settings.lower_th,
        "upper_th": settings.upper_th,
        "doc_grade_top_n": settings.doc_grade_top_n,
        "doc_grade_char_budget": settings.doc_grade_char_budget,
        "retrieval_k": settings.hybrid_candidates,
        "k_trials": K_TRIALS,
        "prompt_template_sha256": template_sha,
        "population": {
            "answerable": len(answerable),
            "unanswerable": len(negatives),
            "labels": _count_labels(cases),
        },
        "cases": cases,
    }
    return frozen


def _count_labels(cases: dict) -> dict:
    out: dict = {}
    for c in cases.values():
        out[c["class"]] = out.get(c["class"], 0) + 1
    return out


def verify_replay() -> None:
    if not FREEZE.exists():
        raise SystemExit(f"no frozen artifact at {FREEZE}; run --mode freeze first")
    old = json.loads(FREEZE.read_text(encoding="utf-8"))
    new = build_freeze()
    bad = [
        qid for qid, c in new["cases"].items()
        if old["cases"].get(qid, {}).get("chunks_payload_sha256") != c["chunks_payload_sha256"]
    ]
    if bad or old["cases"].keys() != new["cases"].keys():
        raise SystemExit(f"REPLAY MISMATCH on {len(bad)} cases: {bad[:5]} - refusing to run")
    print(f"replay verified: {len(new['cases'])} cases byte-identical to freeze")


def _append_row(row: dict) -> None:
    with _lock:
        with CALLS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _completed_pairs() -> set:
    done = set()
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok" and not r.get("operational_failure"):
                done.add((r["case_id"], r["repeat_index"]))
    return done


_capture: contextvars.ContextVar = contextvars.ContextVar("crag_capture", default=None)
_ORIG_AINVOKE_STAGE = None  # set once in run(); router uses ONE event loop for the whole run


async def _spy_ainvoke_stage(stage, messages, structured_model=None, config=None):
    """Single loop-safe spy: records ok/error/latency into the calling task's
    capture dict (contextvar), so concurrent trials never share state."""
    cap = _capture.get()
    t0 = time.time()
    try:
        res = await _ORIG_AINVOKE_STAGE(stage, messages, structured_model=structured_model, config=config)
        if cap is not None:
            cap["ok"] = True
        return res
    except Exception as exc:
        if cap is not None:
            cap["ok"] = False
            cap["error"] = f"{type(exc).__name__}: {exc}"[:300]
        raise
    finally:
        if cap is not None:
            cap["latency_s"] = round(time.time() - t0, 2)


async def _run_one(q: dict, repeat_index: int, attempt: int) -> dict:
    capture: dict = {}
    _capture.set(capture)
    started = time.time()
    try:
        import graph
        from config import config as settings
        from retrieval import get_doc_hash

        docs = graph.hybrid_retriever.hybrid_search(q["question"])
        graded = _graded_subset(docs, settings)
        state = {
            "question": q["question"],
            "docs": docs,
            "lower_th": settings.lower_th,
            "upper_th": settings.upper_th,
        }
        out = await graph.eval_each_doc_node(state, {})

        scores = out.get("doc_scores") or []
        if len(scores) != len(graded):
            raise SystemExit(f"scores/docs misalignment: {len(scores)} vs {len(graded)}")
        pos_by_hash = {get_doc_hash(d): i for i, d in enumerate(graph.all_chunks)}
        graded_pos = [pos_by_hash.get(get_doc_hash(d)) for d in graded]
        top_i = max(range(len(scores)), key=lambda i: scores[i]) if scores else None
        top_pos = graded_pos[top_i] if top_i is not None else None
        row = {
            "case_id": q["id"], "repeat_index": repeat_index, "attempt": attempt,
            "model": MODEL, "temperature": 0.0, "max_tokens": 2048,
            "status": "ok", "operational_failure": not capture.get("ok", False),
            "verdict": out.get("verdict"), "blended": out.get("retrieval_confidence"),
            "certainty": out.get("grader_certainty"), "doc_scores": scores,
            "graded_pos": graded_pos, "top_doc_pos": top_pos,
            "latency_s": capture.get("latency_s"), "run_latency_s": round(time.time() - started, 2),
            "error": capture.get("error"),
        }
    except Exception as exc:
        row = {
            "case_id": q["id"], "repeat_index": repeat_index, "attempt": attempt,
            "model": MODEL, "temperature": 0.0, "max_tokens": 2048,
            "status": "error", "operational_failure": True,
            "verdict": None, "blended": None, "certainty": None,
            "doc_scores": None, "graded_pos": None, "top_doc_pos": None,
            "latency_s": capture.get("latency_s"), "run_latency_s": round(time.time() - started, 2),
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }
    _append_row(row)
    print(f"  {row['case_id']} r{repeat_index} a{attempt} -> {row['verdict']} "
          f"(blended={row['blended']}, certainty={row['certainty']}, {row['latency_s']}s)"
          + (" OPERATIONAL_FAILURE" if row["operational_failure"] else ""))
    return row


def run(k: int) -> None:
    verify_replay()
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if k != frozen.get("k_trials"):
        raise SystemExit(f"--k {k} != pre-registered k_trials {frozen.get('k_trials')}")
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    by_id = {q["id"]: q for q in data["questions"]}
    done = _completed_pairs()
    jobs = [
        (by_id[qid], r)
        for qid in frozen["cases"]
        for r in range(k)
        if (qid, r) not in done
    ]
    print(f"planned {len(frozen['cases']) * k} trials; {len(done)} already ok; running {len(jobs)}")

    def _tasks(jobs):
        sem = asyncio.Semaphore(WORKERS)

        async def task(job):
            q, r = job
            async with sem:
                for attempt in range(MAX_ATTEMPTS):
                    # _run_one writes its own row; a retry appends attempt+1 (never overwrites).
                    row = await _run_one(q, r, attempt)
                    if row.get("status") == "ok" and not row.get("operational_failure"):
                        return
                    if attempt == MAX_ATTEMPTS - 1:
                        return

        return [task(j) for j in jobs]

    if jobs:
        import graph as _g
        global _ORIG_AINVOKE_STAGE
        _ORIG_AINVOKE_STAGE = _g.router.ainvoke_stage
        _g.router.ainvoke_stage = _spy_ainvoke_stage
        hits_before = _g.router.stage_cache_stats()
        try:
            asyncio.run(_await_all(_tasks(jobs)))
        finally:
            _g.router.ainvoke_stage = _ORIG_AINVOKE_STAGE
        hits_after = _g.router.stage_cache_stats()
        print("stage_cache before:", hits_before, "after:", hits_after)
        if json.dumps(hits_before) != json.dumps(hits_after):
            raise SystemExit("stage cache was hit during the run; trials were not independent")
    print(f"calls log: {CALLS}")


async def _await_all(tasks):
    await asyncio.gather(*tasks)


def analyze() -> None:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    cases = frozen["cases"]
    rows_by_case: dict = {}
    op_failures, err_rows = 0, 0
    for line in CALLS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["status"] != "ok":
            err_rows += 1
            continue
        if r["operational_failure"]:
            op_failures += 1
            continue
        rows_by_case.setdefault(r["case_id"], {})[r["repeat_index"]] = r

    k = frozen["k_trials"]
    complete = {qid: rs for qid, rs in rows_by_case.items() if len(rs) >= k}
    missing = [qid for qid in cases if qid not in complete]
    if missing:
        raise SystemExit(f"{len(missing)} cases lack {k} valid trials: {missing[:8]}")

    def majority(verdicts):
        from collections import Counter
        return Counter(verdicts).most_common(1)[0][0]

    print(f"valid trials: {sum(len(rs) for rs in rows_by_case.values())} "
          f"| operational failures: {op_failures} | error rows: {err_rows}")
    print(f"complete cases: {len(complete)}/{len(cases)}\n")

    stable, unstable = 0, []
    grid: dict = {}
    per_case = {}
    for qid, rs in complete.items():
        verdicts = [rs[i]["verdict"] for i in range(k)]
        blends = [rs[i]["blended"] for i in range(k)]
        certs = [rs[i]["certainty"] for i in range(k)]
        maj = majority(verdicts)
        cls = cases[qid]["class"]
        key = (cls, maj)
        grid[key] = grid.get(key, 0) + 1
        same = len(set(verdicts)) == 1
        stable += int(same)
        if not same:
            unstable.append((qid, cls, verdicts))
        top_gold = None
        if cases[qid]["class"] != "UNANSWERABLE":
            gold = set(cases[qid]["gold_chunk_pos"])
            top_gold = [rs[i]["top_doc_pos"] in gold for i in range(k)]
        per_case[qid] = {
            "class": cls, "verdicts": verdicts, "majority": maj,
            "blended_mean": round(sum(blends) / len(blends), 4),
            "blended_min": min(blends), "blended_max": max(blends),
            "certainty_mean": round(sum(certs) / len(certs), 4),
            "top_doc_is_gold": top_gold,
            "n_facts": cases[qid]["n_facts_total"],
            "n_facts_covered": cases[qid]["n_facts_covered"],
            "gold_in_graded": cases[qid]["gold_in_graded"],
        }

    classes = ["FULL", "PARTIAL", "NONE", "UNANSWERABLE"]
    verdicts_order = ["CORRECT", "AMBIGUOUS", "INCORRECT"]
    print("Confusion (rows = deterministic context label, cols = majority verdict):")
    print(f"{'':14s} " + "".join(f"{v:>11s}" for v in verdicts_order) + f"{'n':>6s}")
    for cls in classes:
        row = [grid.get((cls, v), 0) for v in verdicts_order]
        n = sum(row)
        print(f"{cls:14s} " + "".join(f"{c:>11d}" for c in row) + f"{n:>6d}")

    n_cases = len(complete)
    print(f"\nP1 stability: {stable}/{n_cases} = {stable / n_cases:.3f} "
          f"(rule: >= 0.90)  unstable: {[u[0] for u in unstable]}")
    for qid, cls, vs in unstable:
        print(f"   UNSTABLE {qid} [{cls}]: {vs}")

    none_ans = [q for q, c in per_case.items() if c["class"] == "NONE"]
    none_correct = [q for q in none_ans if per_case[q]["majority"] == "CORRECT"]
    full_ans = [q for q, c in per_case.items() if c["class"] == "FULL"]
    full_nontrig = [q for q in full_ans if per_case[q]["majority"] != "CORRECT"]
    negs = [q for q, c in per_case.items() if c["class"] == "UNANSWERABLE"]
    neg_correct = [q for q in negs if per_case[q]["majority"] == "CORRECT"]
    partial = [q for q, c in per_case.items() if c["class"] == "PARTIAL"]

    print(f"\nP2 silent wrong-local (majority CORRECT among NONE): "
          f"{len(none_correct)}/{len(none_ans)} "
          f"= {len(none_correct) / len(none_ans):.3f}" if none_ans else "\nP2: no NONE cases")
    print(f"   cases: {none_correct}")
    print(f"\nP3 over-trigger (majority non-CORRECT among FULL): "
          f"{len(full_nontrig)}/{len(full_ans)} = {len(full_nontrig) / len(full_ans):.3f} (report-only)")
    print(f"   cases: {full_nontrig}")
    print(f"\nPARTIAL answerables: {len(partial)} -> "
          f"{ {v: sum(1 for q in partial if per_case[q]['majority']==v) for v in verdicts_order} }")
    print(f"\nP4 corpus-absent negatives (n={len(negs)}): majority CORRECT = {len(neg_correct)} "
          f"({neg_correct})")
    print(f"   verdicts: {[(q, per_case[q]['verdicts']) for q in negs]}")

    gold_cases = [q for q in per_case if per_case[q]["top_doc_is_gold"] is not None]
    top_gold_frac = None
    if gold_cases:
        top_gold_frac = sum(
            sum(per_case[q]["top_doc_is_gold"]) / k for q in gold_cases
        ) / len(gold_cases)
    print(f"\nTop-graded doc is a gold chunk (answerables, trial-averaged): "
          f"{top_gold_frac:.3f} over n={len(gold_cases)}" if top_gold_frac is not None else "")

    SUMMARY.write_text(json.dumps({
        "frozen_protocol": frozen["protocol"],
        "n_complete_cases": n_cases,
        "operational_failures": op_failures,
        "error_rows": err_rows,
        "grid": {f"{cls}|{v}": grid.get((cls, v), 0) for cls in classes for v in verdicts_order},
        "p1_stability": stable / n_cases,
        "p1_unstable_cases": [u[0] for u in unstable],
        "p2_none_correct": [len(none_correct), len(none_ans)],
        "p3_full_nontrigger": [len(full_nontrig), len(full_ans)],
        "p4_negatives_correct": [len(neg_correct), len(negs)],
        "top_gold_fraction": top_gold_frac,
        "per_case": per_case,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {SUMMARY}")


def worksheet() -> None:
    """SME sufficiency worksheet for the 14 non-FULL answerables (A23 item 6):
    the position predicate cannot adjudicate adjacency, so a human reads the
    graded chunks and marks CAN_ANSWER / CANNOT / UNSURE."""
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    by_id = {q["id"]: q for q in data["questions"]}
    rows = [json.loads(l) for l in CALLS.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok: dict = {}
    for r in rows:
        if r["status"] == "ok" and not r.get("operational_failure"):
            ok.setdefault(r["case_id"], {})[r["repeat_index"]] = r
    import graph  # for the chunk text

    want = {"NONE": 0, "PARTIAL": 1}
    out = {
        "protocol": (
            "SME sufficiency labels over the graded chunks (PROBLEM_LOG A23 item 6). "
            "For each case set `suffices` to CAN_ANSWER if the shown chunks alone fully "
            "answer the question, CANNOT if they cannot, UNSURE if you cannot tell. "
            "Judge only the shown text, not outside knowledge."
        ),
        "cases": [],
    }
    for qid, c in sorted(frozen["cases"].items(), key=lambda kv: (want.get(kv[1]["class"], 9), kv[0])):
        if c["class"] not in want:
            continue
        rs = ok.get(qid) or {}
        best = max(rs.values(), key=lambda r: r["blended"]) if rs else None
        scores = dict(zip(best["graded_pos"], best["doc_scores"])) if best else {}
        ranked = sorted(c["graded_positions"], key=lambda p: -scores.get(p, 0.0))[:6]
        out["cases"].append({
            "case_id": qid,
            "class": c["class"],
            "question": by_id[qid]["question"],
            "expected_verdict": by_id[qid].get("expected_verdict"),
            "n_facts_covered": [c["n_facts_covered"], c["n_facts_total"]],
            "trial_verdicts": [rs[i]["verdict"] for i in sorted(rs)],
            "trial_blended": [round(rs[i]["blended"], 4) for i in sorted(rs)],
            "suffices": "",
            "note": "",
            "graded_chunks": [
                {"position": p, "score": scores.get(p, 0.0),
                 "text": graph.all_chunks[p].page_content}
                for p in ranked
            ],
        })
    path = RESULTS.parent / "review" / f"crag_label_worksheet_{time.strftime('%Y-%m-%d')}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path} ({len(out['cases'])} cases)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["freeze", "run", "analyze", "worksheet"], required=True)
    ap.add_argument("--k", type=int, default=K_TRIALS)
    args = ap.parse_args()

    if args.mode == "freeze":
        if FREEZE.exists():
            verify_replay()
            print(f"freeze already exists and replays identically: {FREEZE}")
            return
        frozen = build_freeze()
        FREEZE.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {FREEZE}")
        print("population:", frozen["population"])
    elif args.mode == "run":
        run(args.k)
    elif args.mode == "worksheet":
        worksheet()
    else:
        analyze()


if __name__ == "__main__":
    main()
