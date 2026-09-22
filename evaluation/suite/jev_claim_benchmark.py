"""Jev claim-level benchmark — Experiment B.

For every required fact (companion claim) Jev independently evaluates support,
contradiction, sufficiency, support direction (DIRECT/PARTIAL/NONE), plus
per-chunk support. One System One request per case (Jev evaluates all
questions in parallel); typed answers + probabilities are persisted.

Jev returns typed answers only — it cannot emit a verbatim evidence quote
(0 output tokens), so the quote-containment guard from claim_evaluator.py is
NOT APPLICABLE here; the substitution (support/sufficiency/contradiction
probabilities + confidence) is recorded for audit.

Run:
    python -B -X utf8 evaluation/suite/jev_claim_benchmark.py
      [--repeats 4 --only a,b,c] [--output evaluation/results/jev_claim_raw_r1.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from evaluator_benchmark_v2 import CASES                 # noqa: E402  frozen 26
from claim_evaluator_benchmark import CLAIMS             # noqa: E402  companion facts
from jev_adapter import (                                # noqa: E402
    JevClient, build_claim_questions, derive_claim_status, format_state,
)
from jev_aggregation import compute_metrics, category_of  # noqa: E402

DEFAULT_OUT = ROOT / "evaluation" / "results" / "jev_claim_raw.json"


def run_claim(
    cids: Sequence[str],
    repeats: int = 1,
    sleep_s: float = 0.0,
) -> List[Dict]:
    client = JevClient()
    all_records: List[Dict] = []
    try:
        for cid in cids:
            for rep in range(1, repeats + 1):
                question, texts, expected = _case(cid)[1:4]
                claims = CLAIMS[cid]
                state = format_state(question, claims, texts)
                questions = build_claim_questions(claims, texts)
                t0 = time.perf_counter()
                res = client.call(state=state, questions=questions)
                dt = time.perf_counter() - t0

                claim_rows: List[Dict] = []
                if res.ok and res.response_json:
                    answers = res.response_json.get("answers", {})
                    for ci, claim in enumerate(claims):
                        d = derive_claim_status(answers, f"c{ci}")
                        claim_rows.append({
                            "claim_index": ci,
                            "claim_text": claim,
                            "status": d["status"],
                            "supported_noul": d["supported_noul"],
                            "contradicted_noul": d["contradicted_noul"],
                            "sufficient_noul": d["sufficient_noul"],
                            "support_type": d["support_type"],
                            "support_probabilities": d["support_probabilities"],
                            "confidence": d["confidence"],
                            "chunk_support": d["chunk_support"],
                            "reason": d["reason"],
                        })

                rec = {
                    "cid": cid,
                    "repeat": rep,
                    "question": question,
                    "claims": list(claims),
                    "n_chunks": len(texts),
                    "expected": expected,
                    "n_claims": len(claims),
                    "claims_status": claim_rows,
                    "latency_s": round(dt, 4),
                    "tokens": res.meta.input_tokens + res.meta.output_tokens,
                    "cost_usd": res.meta.cost_usd,
                    "api_failure": res.api_failure,
                    "parsing_failure": res.parsing_failure,
                    "raw_response": res.response_json,
                    "attempts": res.meta.attempts,
                    "category": category_of(cid),
                }
                all_records.append(rec)
                if sleep_s:
                    time.sleep(sleep_s)
    finally:
        client.close()
    return all_records


def _case(cid: str):
    for c in CASES:
        if c[0] == cid:
            return c
    raise KeyError(cid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--only", default="", help="comma-separated cids; default all 26")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cids = [c[0] for c in CASES]
    if args.only:
        cids = [x.strip() for x in args.only.split(",") if x.strip()]
    all_cases = sorted(set(cids))

    print(f"Jev claim-level benchmark (Experiment B) — model: typesafe/jev-1.13")
    print(f"cases={len(all_cases)} repeats={args.repeats}")
    print("=" * 72)

    records = run_claim(all_cases, repeats=args.repeats, sleep_s=args.sleep)

    for rec in records:
        per = "; ".join(
            f"c{c['claim_index']}={c['status']}(su:{c['supported_noul'] and round(c['supported_noul'],2)},"
            f"sf:{c['sufficient_noul'] and round(c['sufficient_noul'],2)},"
            f"ct:{c['contradicted_noul'] and round(c['contradicted_noul'],2)})"
            for c in rec["claims_status"]
        ) if rec["claims_status"] else "NO-ANSWERS"
        print(f"{rec['cid']:<38} exp={rec['expected']:<12} {per}  {rec['latency_s']:.2f}s")
        if rec["api_failure"]:
            print(f"  API FAILURE: {rec['api_failure']}")
        if rec["parsing_failure"]:
            print(f"  PARSE FAILURE: {rec['parsing_failure']}")
        if not rec["claims_status"] and not rec["api_failure"]:
            print(f"  !! answers missing from 200 response")

    fails = [rec for rec in records if rec["api_failure"] or rec["parsing_failure"]
             or (rec["repeat"] == 1 and not rec["claims_status"])]
    print("\n" + "=" * 72)
    print(f"API failures: {sum(1 for r in records if r['api_failure'])}  "
          f"parsing failures: {sum(1 for r in records if r['parsing_failure'])}")
    lat_ok = [r for r in records if not r["api_failure"] and not r["parsing_failure"]]
    m = compute_metrics([])  # placeholder; telemetry computed below
    if lat_ok:
        avg = sum(r["latency_s"] for r in lat_ok) / len(lat_ok)
        print(f"avg latency (ok calls): {avg*1000:.0f}ms")
    print(f"tokens_total: {sum(r['tokens'] for r in records)}  "
          f"cost: ${sum(r['cost_usd'] or 0 for r in records):.6f}")
    if fails:
        print(f"\nCases with failures: {sorted({r['cid'] for r in fails})}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"run": "jev_claim", "records": records}, f, ensure_ascii=False, indent=1)
    print(f"\nCaptured: {out}")


if __name__ == "__main__":
    main()