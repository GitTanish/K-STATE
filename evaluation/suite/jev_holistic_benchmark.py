"""Jev holistic evaluator benchmark — Experiment A.

Jev (typesafe/jev-1.13 via OpenRouter decisions endpoint) receives the full
state (question + required facts + retrieved evidence) and returns exactly one
verdict (CORRECT / AMBIGUOUS / INCORRECT / UNSUPPORTED) as a typed choice.

Same frozen 26 cases, evidence, required facts (companion claims) and expected
verdicts as evaluator_benchmark_v2. Raw + parsed + telemetry are persisted.

Run:
    python -B -X utf8 evaluation/suite/jev_holistic_benchmark.py
      [--repeats 4 --only a,b,c] [--output evaluation/results/jev_holistic_raw_r1.json]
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
    JevClient, build_holistic_question, extract_holistic_verdict,
    format_state_holistic,
)
from jev_aggregation import compute_metrics, category_of  # noqa: E402

DEFAULT_OUT = ROOT / "evaluation" / "results" / "jev_holistic_raw.json"


def run_holistic(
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
                state = format_state_holistic(question, claims, texts)
                t0 = time.perf_counter()
                res = client.call(state=state, questions=build_holistic_question())
                dt = time.perf_counter() - t0
                verdict_info = extract_holistic_verdict(res)
                rec = {
                    "cid": cid,
                    "repeat": rep,
                    "question": question,
                    "claims": list(claims),
                    "n_chunks": len(texts),
                    "expected": expected,
                    "predicted": verdict_info["verdict"] if verdict_info else None,
                    "probabilities": verdict_info["probabilities"] if verdict_info else None,
                    "confidence": verdict_info["confidence"] if verdict_info else None,
                    "latency_s": round(dt, 4),
                    "tokens": res.meta.input_tokens + res.meta.output_tokens,
                    "cost_usd": res.meta.cost_usd,
                    "api_failure": res.api_failure,
                    "parsing_failure": res.parsing_failure if not verdict_info and res.ok else None,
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
    print(f"Jev holistic benchmark (Experiment A) — model: {sys.path and 'typesafe/jev-1.13'}")
    print(f"cases={len(all_cases)} repeats={args.repeats}")
    print("=" * 72)

    records = run_holistic(all_cases, repeats=args.repeats, sleep_s=args.sleep)

    for rec in records:
        if rec["repeat"] == 1 or args.quiet is False:
            got = rec["predicted"] or "ERROR"
            ok = got == rec["expected"]
            flag = "PASS" if ok else "** FAIL **"
            print(f"{rec['cid']:<38} exp={rec['expected']:<12} got={got:<12} {flag} "
                  f"conf={rec['confidence'] and round(rec['confidence'],3)} {rec['latency_s']:.2f}s")
            if rec["api_failure"]:
                print(f"  API FAILURE: {rec['api_failure']}")
            if rec["parsing_failure"]:
                print(f"  PARSE FAILURE: {rec['parsing_failure']}")

    m = compute_metrics(records)
    print("\n" + "=" * 72)
    print(f"Routing accuracy        : {m['accuracy']:.1%} ({m['n_correct']}/{m['n']})")
    print(f"FALSE-CORRECT rate      : {m['false_correct_rate']:.1%}")
    print(f"False-INCORRECT rate    : {m['false_incorrect_rate']:.1%}")
    print(f"AMBIGUOUS rate          : {m['ambiguous_rate']:.1%}")
    print(f"UNSUPPORTED rate        : {m['unsupported_rate']:.1%}")
    print(f"API failures : {m['n_api_failures']}   parsing failures: {m['n_parsing_failures']}")
    lat = m["latency_s"]
    if lat["count"]:
        print(f"Latency: avg {lat['mean_s']*1000:.0f}ms  p50 {lat['p50_s']*1000:.0f}ms  "
              f"p95 {lat['p95_s']*1000:.0f}ms  total {lat['total_s']:.1f}s")
    print(f"Tokens: {m['tokens_total']}   est/actual cost: ${m['cost_usd_total']:.6f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"run": "jev_holistic", "records": records, "metrics": m},
                  f, ensure_ascii=False, indent=1)
    print(f"\nCaptured: {out}")


if __name__ == "__main__":
    main()