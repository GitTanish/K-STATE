"""Stratified span-question population run, with paired mutants.

STRATA (population = 85 non-header manifest anchors, >=25 chars; totals row printed in
anchor_totals_2026-10-12.json)

  CLEAN      23  source-verbatim AND in the frozen gate context    prediction >= 0.90
  RENDERING  35  in context, NOT source-verbatim                  within 0.10 of CLEAN
                  (book text rendered differently by two pipelines)
  PROVENANCE 19  absent, not source-verbatim                      0.40-0.70 mid band
  TRUE_LOSS   8  source-verbatim AND absent                       low

PAIRED MUTANTS: every mutated claim is judged alongside its UNMUTATED TWIN against the
  same frozen context, so each pair yields a difference score and an uninterpretable pair
  (twin reads low) is caught rather than contaminating the null.
    mutant  prediction low
    twin    prediction high

3 reps per question (measured sd 0.0078), append-only JSONL, frozen sha256 contexts.
Old-negative content-claims ride as a recorded control, expected high, known blind.

PREDICTIONS ARE FROZEN ABOVE, BEFORE THE FIRST CALL.

Run: .venv/Scripts/python.exe span_population_run.py --mode smoke|run|score
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
CTX = R / "gate_repro_contexts.json"
MUT = R / "mutation_negatives_2026-10-12.json"
LOG = R / "span_population_2026-10-12.calls.jsonl"
OUT = R / "span_population_2026-10-12.json"

JUDGE_MODEL = "jev-1.13.0"
N_REPS = 3
WORKERS = 4
PACE_S = 0.05
MAX_RETRIES = 2

PREDICTIONS = {
    "CLEAN": {"lo": 0.90, "hi": None, "text": ">=0.90"},
    "RENDERING": {"lo": None, "hi": None, "text": "within 0.10 of CLEAN"},
    "PROVENANCE": {"lo": 0.40, "hi": 0.70, "text": "0.40-0.70"},
    "TRUE_LOSS": {"lo": 0.0, "hi": 0.40, "text": "low (<0.40)"},
    "MUTANT_CLAIM": {"lo": 0.0, "hi": 0.40, "text": "low (<0.40)"},
    "MUTANT_TWIN": {"lo": 0.60, "hi": None, "text": "high (>=0.60)"},
}

Q = ("Is the following statement supported by the supplied evidence? Statement, quoted "
     "verbatim from the source: \"%s\" Judge only the supplied evidence; do not use "
     "outside knowledge.")

_lock = threading.Lock()
_done = 0


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_items() -> List[Dict[str, Any]]:
    from source_search import load, _norm
    BOOKS = load()
    CORPUS = {k: " ".join(_norm("\n".join(v["pages"])).split()).lower()
              for k, v in BOOKS.items()}
    ALL = " || ".join(CORPUS.values())

    man = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
    mf = {c["case_id"]: c["required_facts"] for c in man["cases"]}
    ctx = json.loads(CTX.read_text(encoding="utf-8"))
    gate = {cid: cf(v["text"]) for cid, v in ctx["contexts"].items()}
    gchunks = {cid: v["text"].split("\n\n") for cid, v in ctx["contexts"].items()}

    items: List[Dict[str, Any]] = []
    for cid, facts in mf.items():
        for f in facts:
            for a in (f.get("gold_anchors") or []):
                t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
                if len(t) < 25 or t.startswith("["):
                    continue
                lo = cf(t)
                verb = lo in ALL
                inctx = (cid in gate) and (lo in gate[cid]
                                           or any(lo in cf(c) for c in gchunks[cid]))
                stratum = ((("CLEAN" if verb else "RENDERING") if inctx else
                            ("TRUE_LOSS" if verb else "PROVENANCE")))
                items.append({"stratum": stratum, "case": cid, "fact": f["fact_id"],
                              "claim": t, "context_sha": ctx["contexts"][cid]["sha256"],
                              "prediction": PREDICTIONS[stratum]["text"]})
    # paired mutants
    mut = json.loads(MUT.read_text(encoding="utf-8"))
    for m in mut["negatives"]:
        src_case = m["derived_from"].split("/")[0]
        if src_case not in ctx["contexts"]:
            continue
        items.append({"stratum": "MUTANT_CLAIM", "case": src_case,
                      "fact": m["derived_from"], "claim": m["judged_claim"],
                      "context_sha": ctx["contexts"][src_case]["sha256"],
                      "prediction": PREDICTIONS["MUTANT_CLAIM"]["text"],
                      "mut_id": m["case_id"], "mutation": m["mutation"]})
        items.append({"stratum": "MUTANT_TWIN", "case": src_case,
                      "fact": m["derived_from"], "claim": m["expected_evidence"],
                      "context_sha": ctx["contexts"][src_case]["sha256"],
                      "prediction": PREDICTIONS["MUTANT_TWIN"]["text"],
                      "mut_id": m["case_id"], "mutation": m["mutation"]})
    return items


def one_call(item: Dict[str, Any], rep: int, ctx_text: Dict[str, str], local) -> Dict[str, Any]:
    from jev_adapter import JevClient
    if not hasattr(local, "c"):
        local.c = JevClient(model=JUDGE_MODEL)
    st = "Question: %s\n\nRetrieved evidence chunks:\n%s" % (
        "Is the following statement supported by the supplied evidence?", ctx_text[item["case"]])
    rec = {"stratum": item["stratum"], "case": item["case"], "fact": item["fact"],
           "rep": rep, "judge_model": JUDGE_MODEL,
           "state_sha256": sha(st), "context_sha256": item["context_sha"],
           "claim": item["claim"][:200], "prediction": item["prediction"],
           "verdict": None, "operational_failure": None}
    q = {"claim": {"type": "noul", "instructions": Q % item["claim"],
                   "criteria": {"true": "The supplied evidence supports this statement.",
                                "false": "The supplied evidence does not support this "
                                         "statement."}}}
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = local.c.call(state=st, questions=q)
        except Exception as exc:
            rec["operational_failure"] = f"transport:{type(exc).__name__}"
        else:
            rec["status"] = r.meta.raw_status
            v = ((r.response_json or {}).get("answers", {}).get("claim", {}) or {}).get("noul")
            if r.ok and v is not None:
                rec["verdict"] = float(v)
                rec["attempt"] = attempt
                return rec
            rec["operational_failure"] = r.api_failure or r.parsing_failure or f"http_{r.meta.raw_status}"
        time.sleep(min(2 ** attempt, 4))
    rec["retries_exhausted"] = True
    return rec


def run(items: List[Dict[str, Any]], reps: int) -> None:
    global _done
    import jev_adapter  # noqa: F401
    from jev_adapter import JevClient

    ctx = json.loads(CTX.read_text(encoding="utf-8"))
    ctx_text = {c["case_id"]: ctx["contexts"][c["case_id"]]["text"] for c in ctx["cases"]}
    local = threading.local()
    jobs = [(it, r) for it in items for r in range(reps)]
    total = len(jobs)
    print(f"dispatching {total} calls ({reps} reps x {len(items)} questions) -> {LOG.name}")

    def work(job):
        global _done
        it, r = job
        rec = one_call(it, r, ctx_text, local)
        with _lock:
            with LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _done += 1
            n = _done
        if n % 50 == 0 or n == total:
            print(f"  {n}/{total}", flush=True)
        time.sleep(PACE_S)
        return rec

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(work, jobs))


def score() -> Dict[str, Any]:
    rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r.get("verdict") is not None]
    by: Dict[str, list] = {}
    for r in ok:
        by.setdefault(r["stratum"], []).append(r["verdict"])
    summ = {}
    for k, v in by.items():
        summ[k] = {"n": len(v), "mean": round(sum(v) / len(v), 4),
                   "min": round(min(v), 4), "max": round(max(v), 4),
                   "median": round(sorted(v)[len(v) // 2], 4),
                   "frac_ge_0.4": round(sum(1 for x in v if x >= 0.4) / len(v), 4),
                   "frac_ge_0.6": round(sum(1 for x in v if x >= 0.6) / len(v), 4)}
    # paired mutant difference scores
    mut_rows = {}
    for r in ok:
        if r["stratum"] not in ("MUTANT_CLAIM", "MUTANT_TWIN"):
            continue
        key = (r["case"], r["fact"], r["rep"])
        mut_rows.setdefault(key, {})[r["stratum"]] = r["verdict"]
    diffs = [(v["MUTANT_TWIN"] - v["MUTANT_CLAIM"]) for v in mut_rows.values()
             if len(v) == 2]
    uninterpret = sum(1 for d in diffs if d <= 0)
    summ["PAIRED_DIFF"] = {"n": len(diffs), "mean": round(sum(diffs) / len(diffs), 4) if diffs else None,
                          "min": round(min(diffs), 4) if diffs else None,
                          "uninterpretable_pairs": uninterpret}
    return {
        "label": "span_population_run1",
        "judge_model": JUDGE_MODEL, "n_reps": N_REPS,
        "n_calls": len(rows), "n_ok": len(ok),
        "operational_failures": len(rows) - len(ok),
        "failure_kinds": sorted({str(r["operational_failure"])[:40] for r in rows
                                 if r.get("operational_failure")}),
        "predictions_frozen_before_run": PREDICTIONS,
        "strata": summ,
        "per_call_rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "run", "score"), default="smoke")
    ap.add_argument("--reps", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "score":
        s = score()
        OUT.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in s.items() if k != "per_call_rows"},
                         ensure_ascii=False, indent=1))
        return

    items = build_items()
    from collections import Counter
    print("strata:", dict(Counter(i["stratum"] for i in items)))
    if args.mode == "smoke":
        run(items[:4], args.reps or 2)
        s = score()
        print(json.dumps({k: v for k, v in s.items() if k != "per_call_rows"},
                         ensure_ascii=False, indent=1))
        print("\nSMOKE COMPLETE")
        return
    run(items, args.reps or N_REPS)
    s = score()
    OUT.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "per_call_rows"},
                     ensure_ascii=False, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
