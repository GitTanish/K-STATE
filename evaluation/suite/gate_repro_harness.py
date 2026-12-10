"""Answerability-gate reproducibility harness (Experiment 1).

Question: do the same cases receive STABLE decisions across repeated judgments?

Design (frozen before any result is inspected):
  * 56 primary cases: 43 answerable + 13 corpus-grounded negatives.
  * Contexts retrieved ONCE (k=12), saved with sha256, and replay-verified
    byte-identical on every subsequent invocation.
  * gpt-oss-20b at temperature 0.0, reasoning_effort=low, max_tokens=400.
  * 10 identical judgments per case = 560 calls.
  * The single-judgment baseline is call index 0 of that same set, so baseline and
    repeats are measured under byte-identical inputs. The historical artifacts are
    NOT used as the baseline, because they were produced under a different dataset,
    a different retrieval budget and unfrozen contexts.
  * Every raw response is appended to a JSONL log that is only ever written to in
    append mode. A blank or unparseable verdict is an OPERATIONAL FAILURE, never
    an abstention.
  * gpt-oss is a reasoning model: the verdict marker is read from the LAST
    occurrence, and the raw response is preserved verbatim either way.

Modes:
  freeze   build+verify contexts, no API calls
  smoke    3 cases x 3 repeats + schema/append/replay validation (cheap)
  run      the full 56 x 10 experiment

Run:
  $env:PYTHONIOENCODING='utf-8'; .venv/Scripts/python.exe evaluation/suite/gate_repro_harness.py --mode freeze
  ... --mode smoke
  ... --mode run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
NEGATIVES = RESULTS / "gate_repro_negatives_n001_n006.json"
CONTEXTS = RESULTS / "gate_repro_contexts.json"
CALLS_LOG = RESULTS / "gate_repro_run1_2026-10-12.calls.jsonl"

NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0.0
MAX_TOKENS = 400
REASONING_EFFORT = "low"
K_CONTEXT = 12
N_REPEATS = 10
TIMEOUT_S = 600.0
MAX_RETRIES = 2
WORKERS = 2
PACE_S = 0.2

# The gate must judge the SUPPLIED CONTEXT, not the model's knowledge. Without the
# "recognising a term is not sufficient" clause, n003 (GELU) and n004 (AdamW) would
# measure prompt design rather than an intrinsic limit of the judge.
SYSTEM_PROMPT = (
    "You are an answerability gate for a retrieval-augmented system.\n\n"
    "Your task is to decide whether the SUPPLIED CONTEXT alone contains enough "
    "information to answer the given question. You are NOT answering the question.\n\n"
    "Rules:\n"
    "- Use ONLY the supplied context. Do not use any outside, background or "
    "pretrained knowledge, even when you are confident it is correct.\n"
    "- The context contains enough information only if a definite answer can be "
    "produced from it, including a definite yes/no or a definite negative.\n"
    "- If answering requires a fact, number, name, definition or comparison that "
    "is not present in the supplied context, then it is NOT answerable.\n"
    "- Recognising the topic, or knowing that a named term relates to the subject, "
    "is NOT sufficient. The specific information must be in the context.\n"
    "- Judge only the supplied context.\n\n"
    "End your response with exactly one line, in this form, with nothing after it:\n"
    "VERDICT: ANSWERABLE\n"
    "or\n"
    "VERDICT: UNANSWERABLE"
)

USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Supplied context:\n"
    "{context}\n\n"
    "Decide whether the supplied context alone is sufficient to answer the question."
)

VERDICT_RE = re.compile(r"VERDICT:\s*(ANSWERABLE|UNANSWERABLE)", re.IGNORECASE)

_lock = threading.Lock()
_calls_done = 0


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- case loading

def load_primary_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    for q in data["questions"]:
        if q["answerability"] == "answerable":
            cases.append({
                "case_id": q["id"],
                "question": q["question"],
                "truth": "ANSWERABLE",
                "class": "dataset_answerable",
            })
        else:
            cases.append({
                "case_id": q["id"],
                "question": q["question"],
                "truth": "UNANSWERABLE",
                "class": "corpus_negative",
            })
    negs = json.loads(NEGATIVES.read_text(encoding="utf-8"))
    for r in negs["records"]:
        if not r.get("verified"):
            raise SystemExit(f"refusing to use unverified negative {r['case_id']}")
        cases.append({
            "case_id": r["case_id"],
            "question": r["question"],
            "truth": "UNANSWERABLE",
            "class": "corpus_negative_authored",
        })
    n_ans = sum(1 for c in cases if c["truth"] == "ANSWERABLE")
    n_una = sum(1 for c in cases if c["truth"] == "UNANSWERABLE")
    if (n_ans, n_una) != (43, 13):
        raise SystemExit(
            f"expected 43 answerable + 13 unanswerable, got {n_ans}+{n_una}. "
            "The frozen protocol is 56 cases; refusing to run a different one."
        )
    return cases


# ------------------------------------------------------------ context freezing

def build_contexts(cases: List[Dict[str, Any]], quiet: bool = False) -> Dict[str, Dict[str, Any]]:
    from graph import hybrid_retriever

    out: Dict[str, Dict[str, Any]] = {}
    for c in cases:
        docs = hybrid_retriever.hybrid_search(c["question"], k=K_CONTEXT)[:K_CONTEXT]
        text = "\n\n".join(d.page_content for d in docs)
        out[c["case_id"]] = {
            "sha256": sha256_text(text),
            "n_chunks": len(docs),
            "text_len": len(text),
            # The full frozen text is stored so the artifact records the exact
            # bytes sent to the model. The replay check independently proves the
            # corpus still produces those same bytes.
            "text": text,
            "text_head": text[:400],
            "text_tail": text[-400:],
        }
        if not quiet:
            print(f"  froze {c['case_id']}: {len(docs)} chunks, {len(text)} chars, "
                  f"sha={out[c['case_id']]['sha256'][:12]}")
    return out


def save_contexts(ctx: Dict[str, Dict[str, Any]], cases: List[Dict[str, Any]]) -> None:
    payload = {
        "created": "2026-10-12",
        "k_context": K_CONTEXT,
        "n_cases": len(ctx),
        "protocol_note": "Contexts are the FROZEN inputs. They are retrieved once and "
                         "re-verified byte-identical on every run via sha256 + head/tail.",
        "cases": cases,
        "contexts": ctx,
    }
    CONTEXTS.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {CONTEXTS}")


def load_frozen() -> tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    if not CONTEXTS.exists():
        raise SystemExit(f"no frozen contexts at {CONTEXTS}; run --mode freeze first")
    payload = json.loads(CONTEXTS.read_text(encoding="utf-8"))
    ctx = payload["contexts"]
    cases = payload["cases"]
    # replay check: re-retrieve and confirm byte-identical to the stored bytes
    fresh = build_contexts(cases, quiet=True)
    drift = [cid for cid, v in ctx.items() if fresh[cid]["sha256"] != v["sha256"]]
    if drift:
        raise SystemExit(
            f"REPLAY CHECK FAILED: {len(drift)} context(s) drifted: {drift}. "
            "Inputs are not frozen; refusing to run."
        )
    for cid, v in ctx.items():
        if sha256_text(v["text"]) != v["sha256"]:
            raise SystemExit(f"stored text for {cid} does not match its own sha256")
    print(f"replay check OK: {len(ctx)} contexts byte-identical (stored text verified)")
    return ctx, cases


# ------------------------------------------------------------------ API calls

def judge_once(case: Dict[str, Any], ctx_text: str, repeat_index: int,
               attempt: int = 0) -> Dict[str, Any]:
    import httpx

    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                question=case["question"], context=ctx_text)},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": REASONING_EFFORT,
        "stream": False,
    }
    t0 = time.perf_counter()
    rec: Dict[str, Any] = {
        "case_id": case["case_id"],
        "truth": case["truth"],
        "repeat_index": repeat_index,
        "attempt": attempt,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": REASONING_EFFORT,
        "verdict": None,
        "operational_failure": None,
    }
    try:
        resp = httpx.post(
            NIM_URL,
            headers={
                "Authorization": "Bearer " + _nim_key(),
                "Content-Type": "application/json",
            },
            json=body,
            timeout=TIMEOUT_S,
        )
    except Exception as exc:
        rec.update(status=None, latency_s=round(time.perf_counter() - t0, 3),
                   operational_failure=f"transport: {type(exc).__name__}: {exc}")
        return rec

    rec["status"] = resp.status_code
    rec["latency_s"] = round(time.perf_counter() - t0, 3)
    try:
        data = resp.json()
    except Exception as exc:
        rec["raw"] = resp.text[:2000]
        rec["operational_failure"] = f"json_decode: {exc}"
        return rec

    if resp.status_code != 200:
        rec["raw_error"] = data
        rec["operational_failure"] = f"http_{resp.status_code}"
        return rec

    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    rec["raw_content"] = content
    rec["finish_reason"] = choice.get("finish_reason")
    usage = data.get("usage") or {}
    rec["usage"] = usage

    matches = VERDICT_RE.findall(content)
    if not matches:
        rec["operational_failure"] = "no_verdict_marker"
    else:
        rec["verdict"] = matches[-1].upper()
        if len(matches) > 1:
            rec["verdict_marker_count"] = len(matches)
    return rec


def _nim_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("NVIDIA_API_KEY="):
            return line.split("=", 1)[1].strip()
    return os.environ.get("NVIDIA_API_KEY", "")


def append_call(rec: Dict[str, Any]) -> None:
    with _lock:
        with CALLS_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def judge_with_retry(case: Dict[str, Any], ctx_text: str, repeat_index: int) -> Dict[str, Any]:
    """Bounded retries. EVERY attempt is appended to the log, so a retried call
    leaves a full trail and no verdict is ever silently replaced by an earlier
    failure. Returns the final attempt's record with retry metadata attached."""
    last = None
    for attempt in range(MAX_RETRIES + 1):
        rec = judge_once(case, ctx_text, repeat_index, attempt=attempt)
        append_call(rec)
        last = rec
        if not rec.get("operational_failure"):
            return rec
        # only retry on transport/transient classes, never on a parse failure
        kind = str(rec["operational_failure"])
        if kind.startswith(("transport", "http_429", "http_502", "http_503", "http_504")):
            time.sleep(min(2 ** attempt, 8))
            continue
        return rec
    if last is not None:
        last["retries_exhausted"] = True
    return last


def run_calls(cases: List[Dict[str, Any]], ctx: Dict[str, Dict[str, Any]],
              repeats: int, only: Optional[set] = None) -> None:
    global _calls_done
    CALLS_LOG.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(c, r) for c in cases if (only is None or c["case_id"] in only)
            for r in range(repeats)]
    total = len(jobs)
    print(f"dispatching {total} calls ({repeats} repeats x {len(jobs)//repeats} cases) "
          f"-> {CALLS_LOG.name}")

    def work(item):
        global _calls_done
        c, r = item
        rec = judge_with_retry(c, c["_ctx_text"], r)
        with _lock:
            _calls_done += 1
            n = _calls_done
        if n % 20 == 0 or n == total:
            print(f"  {n}/{total} calls", flush=True)
        time.sleep(PACE_S)
        return rec

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(work, jobs))


# ----------------------------------------------------------------- scoring

def score(label: str = "run1") -> Dict[str, Any]:
    from collections import Counter

    if not CALLS_LOG.exists():
        return {"error": "no calls log"}
    rows = [json.loads(l) for l in CALLS_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]

    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_case.setdefault(r["case_id"], []).append(r)

    per_case = []
    for cid, rs in sorted(by_case.items()):
        valid = [r for r in rs if r.get("verdict")]
        ops = [r for r in rs if r.get("operational_failure")]
        counts = Counter(r["verdict"] for r in valid)
        single = next((r["verdict"] for r in sorted(rs, key=lambda x: x["repeat_index"])
                       if r.get("verdict")), None)
        repeats_set = sorted(counts) or []
        if not counts:
            repeated = None
        elif len(counts) == 1:
            repeated = repeats_set[0]
        else:
            top = max(counts.values())
            tied = [v for v, n in counts.items() if n == top]
            repeated = "UNDETERMINED" if len(tied) > 1 else tied[0]
        truth = rs[0]["truth"]
        per_case.append({
            "case_id": cid,
            "truth": truth,
            "n_calls": len(rs),
            "n_valid": len(valid),
            "n_operational_failures": len(ops),
            "failure_kinds": sorted({r["operational_failure"] for r in ops}),
            "single_verdict": single,
            "repeated_verdict": repeated,
            "verdict_counts": dict(counts),
            "all_agree": len(counts) <= 1,
            "mean_latency_s": round(sum(r.get("latency_s", 0) for r in rs) / len(rs), 3),
        })

    def rate(pred_key: str):
        fa = ta = 0
        a_tot = u_tot = 0
        for p in per_case:
            v = p[pred_key]
            if p["truth"] == "ANSWERABLE":
                a_tot += 1
                if v == "UNANSWERABLE":
                    fa += 1
            else:
                u_tot += 1
                if v == "ANSWERABLE":
                    ta += 1
        return {
            "false_abstain": fa, "false_abstain_base": a_tot,
            "false_abstain_rate": round(fa / a_tot, 4) if a_tot else None,
            "false_accept": ta, "false_accept_base": u_tot,
            "false_accept_rate": round(ta / u_tot, 4) if u_tot else None,
        }

    n_agree = sum(1 for p in per_case if p["all_agree"])
    return {
        "label": label,
        "n_cases": len(per_case),
        "n_calls": len(rows),
        "stability_agreement": round(n_agree / len(per_case), 4) if per_case else None,
        "unstable_cases": [p["case_id"] for p in per_case if not p["all_agree"]],
        "single_judgment": rate("single_verdict"),
        "repeated_judgment": rate("repeated_verdict"),
        "agreement_single_vs_repeated": round(
            sum(1 for p in per_case if p["single_verdict"] == p["repeated_verdict"])
            / len(per_case), 4) if per_case else None,
        "operational_failure_calls": sum(1 for r in rows if r.get("operational_failure")),
        "per_case": per_case,
        "acceptance": {
            "A2_stability_agreement": round(n_agree / len(per_case), 4) if per_case else None,
            "A3_false_abstain": rate("single_verdict")["false_abstain_rate"],
            "A4_false_accept": rate("single_verdict")["false_accept_rate"],
        },
    }


# --------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("freeze", "smoke", "run", "score"), default="smoke")
    ap.add_argument("--only", default="")
    ap.add_argument("--repeats", type=int, default=0, help="0 = protocol default")
    args = ap.parse_args()

    if args.mode == "freeze":
        cases = load_primary_cases()
        ctx = build_contexts(cases)
        save_contexts(ctx, cases)
        print("context freeze complete")
        return

    if args.mode == "score":
        print(json.dumps(score(), ensure_ascii=False, indent=1))
        return

    # every non-freeze mode re-verifies the frozen inputs before spending a call
    ctx, cases = load_frozen()
    for c in cases:
        c["_ctx_text"] = ctx[c["case_id"]]["text"]

    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    if args.mode == "smoke":
        smoke_cases = [c for c in cases if c["case_id"] in
                       {cases[0]["case_id"], cases[-1]["case_id"], "n001"}]
        reps = args.repeats or 3
        run_calls(smoke_cases, ctx, reps, only=None)
        s = score(label="smoke")
        print(json.dumps(s, ensure_ascii=False, indent=1))
        print("\nSMOKE COMPLETE - inspect above before authorising --mode run")
        return

    reps = args.repeats or N_REPEATS
    run_calls(cases, ctx, reps, only=only)
    s = score(label="run1")
    (RESULTS / "gate_repro_run1_2026-10-12.json").write_text(
        json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "per_case"},
                     ensure_ascii=False, indent=1))
    print(f"\nwrote {RESULTS / 'gate_repro_run1_2026-10-12.json'}")


if __name__ == "__main__":
    main()
