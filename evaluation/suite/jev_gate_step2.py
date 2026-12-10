"""Step 2: the Jev answerability gate, typed and decomposed, on the 56 frozen contexts.

Design (revised after reading the TypeSafe docs, which prescribe decomposition
rather than one compound judgment):

  STATE      the frozen sha256 context, in s8.12's exact state shape
             ("Question: ... \n\nRetrieved evidence chunks:\n..."), so the ONLY
             change from s8.12 is where the context comes from. state_sha256 is
             recorded so drift is detectable.
  QUESTIONS   one Noul per required fact + the s8.12 collective-sufficiency
             question, in the SAME call. Question types mix in one request, so
             the collective and decomposed designs are measured on the same
             instrument at zero extra cost.
  REPS        10 per case = 560 calls, call-count symmetry with Experiment 1 so
             A2 compares cleanly. Rep 1 permutes question order (tie-breaker for
             the docs' "questions are independent" claim); A2 is measured on the
             9 canonical reps only.

Gate rule, in code, auditable: answerable iff min(noul over facts) >= tau.
tau is swept, not pre-set: with noul in [0,1] one run yields A3 vs A4 as a
function of tau, and the pre-registered thresholds (A3<=10%, A4<=15%) become
lines on that curve.

Noul has no confidence field, so the two-condition gate of Rule 3 is enforced by
the question type rather than policed by prompt text.

Append-only JSONL; every raw response preserved, including response_model so
version drift is visible in the artifact.

Run: .venv/Scripts/python.exe evaluation/suite/jev_gate_step2.py --mode smoke|run|score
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
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
CTX = R / "gate_repro_contexts.json"
LOG = R / "jev_gate_step2_2026-10-12.calls.jsonl"
OUT = R / "jev_gate_step2_2026-10-12.json"

JUDGE_MODEL = "jev-1.13.0"
N_REPS = 10
WORKERS = 4
PACE_S = 0.05
MAX_RETRIES = 3

# s8.12's exact collective question, verbatim, with its explicit negative criteria.
COLLECTIVE_NOUL = {
    "type": "noul",
    "instructions": (
        "Can this question be answered using ONLY the supplied evidence? "
        "A definite answer must exist, including a definite yes/no or a genuine negative."
    ),
    "criteria": {
        "true": "A definite answer can be produced from this evidence.",
        "false": "No definite answer exists in this evidence: either it requires "
                 "outside facts, the topic is present but the specific condition "
                 "is missing, or the named term never appears.",
    },
}
COLLECTIVE_CHOICE = {
    "type": "choice",
    "instructions": (
        "Can this question be answered using ONLY the supplied evidence? "
        "A definite answer must exist, including a definite yes/no or a genuine negative."
    ),
    "criteria": {
        "true": "A definite answer can be produced from this evidence.",
        "false": "No definite answer exists in this evidence: either it requires "
                 "outside facts, the topic is present but the specific condition "
                 "is missing, or the named term never appears.",
    },
}

_lock = threading.Lock()
_done = 0


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ cases

def load_cases() -> List[Dict[str, Any]]:
    ctx = json.loads(CTX.read_text(encoding="utf-8"))
    man = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
    mf = {c["case_id"]: c["required_facts"] for c in man["cases"]}
    out = []
    for c in ctx["cases"]:
        cid = c["case_id"]
        ctx_text = ctx["contexts"][cid]["text"]
        frozen_sha = ctx["contexts"][cid]["sha256"]
        # the context actually sent must hash to the frozen value
        assert sha(ctx_text) == frozen_sha, f"frozen context sha mismatch for {cid}"
        state = "Question: %s\n\nRetrieved evidence chunks:\n%s" % (c["question"], ctx_text)
        facts = [f["statement"] for f in mf.get(cid, [])]
        out.append({
            "case_id": cid,
            "question": c["question"],
            "truth": c["truth"],
            "class": c["class"],
            "state": state,
            "state_sha256": sha(state),
            "context_sha256": frozen_sha,
            "facts": facts,
        })
    n_ans = sum(1 for c in out if c["truth"] == "ANSWERABLE")
    n_una = sum(1 for c in out if c["truth"] == "UNANSWERABLE")
    n_facts = sum(1 for c in out if c["facts"])
    print(f"cases: {len(out)}  (answerable {n_ans}, unanswerable {n_una})")
    print(f"cases with required facts (per-fact gate applies): {n_facts}")
    return out


def build_questions(facts: List[str], permute: bool) -> Tuple[Dict[str, Any], List[str]]:
    q: Dict[str, Any] = {
        "collective_noul": dict(COLLECTIVE_NOUL),
        "collective_choice": dict(COLLECTIVE_CHOICE),
    }
    order: List[str] = ["collective_noul", "collective_choice"]
    for i, st in enumerate(facts):
        key = f"fact_{i:02d}"
        q[key] = {
            "type": "noul",
            "instructions": (
                "Is the following statement supported by the supplied evidence? "
                "Statement: \"%s\" Judge only the supplied evidence; do not use "
                "outside knowledge." % st
            ),
            "criteria": {
                "true": "The supplied evidence supports this statement.",
                "false": "The supplied evidence does not support this statement.",
            },
        }
        order.append(key)
    if permute:
        order = list(reversed(order))
        q = {k: q[k] for k in order}
    return q, order


# ------------------------------------------------------------------ calls

def _client(st):
    if not hasattr(st, "c"):
        from jev_adapter import JevClient
        st.c = JevClient(model=JUDGE_MODEL)
    return st.c


def one_call(case: Dict[str, Any], rep: int, permute: bool, local) -> Dict[str, Any]:
    q, order = build_questions(case["facts"], permute)
    rec: Dict[str, Any] = {
        "case_id": case["case_id"], "rep": rep, "truth": case["truth"],
        "judge_model": JUDGE_MODEL, "permuted_order": permute,
        "state_sha256": case["state_sha256"],
        "context_sha256": case["context_sha256"],
        "question_order": order, "n_questions": len(order),
        "nouls": {}, "choice": None, "raw_answers": None,
        "operational_failure": None,
    }
    t0 = time.perf_counter()
    try:
        r = _client(local).call(state=case["state"], questions=q)
    except Exception as exc:
        rec["operational_failure"] = f"transport: {type(exc).__name__}: {exc}"
        rec["latency_s"] = round(time.perf_counter() - t0, 3)
        return rec
    rec["latency_s"] = round(time.perf_counter() - t0, 3)
    rec["status"] = r.meta.raw_status
    rec["usage_input_tokens"] = r.meta.input_tokens
    rec["cost_usd"] = r.meta.cost_usd
    if not r.ok:
        rec["operational_failure"] = r.api_failure or r.parsing_failure or "not ok"
        return rec
    answers = (r.response_json or {}).get("answers", {})
    rec["raw_answers"] = answers          # every raw verdict preserved
    rec["response_meta"] = {
        "response_id": r.meta.response_id, "generation_id": r.meta.generation_id,
        "attempts": r.meta.attempts,
    }
    for k in order:
        v = answers.get(k) or {}
        if not isinstance(v, dict):
            continue
        if "noul" in v:
            rec["nouls"][k] = v.get("noul")
        elif "choice" in v:
            rec["choice"] = v.get("choice")
        elif "score" in v:
            rec.setdefault("scores", {})[k] = v.get("score")
    return rec


def append(rec: Dict[str, Any]) -> None:
    with _lock:
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(cases: List[Dict[str, Any]], reps: int, only: Optional[set] = None) -> None:
    global _done
    LOG.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(c, r) for c in cases if (only is None or c["case_id"] in only)
            for r in range(reps)]
    total = len(jobs)
    print(f"dispatching {total} calls ({reps} reps x {len(jobs)//reps} cases) -> {LOG.name}")

    local = threading.local()

    def work(item):
        global _done
        c, r = item
        rec = one_call(c, r, permute=(r == 1), local=local)
        append(rec)
        with _lock:
            _done += 1
            n = _done
        if n % 50 == 0 or n == total:
            print(f"  {n}/{total} calls", flush=True)
        time.sleep(PACE_S)
        return rec

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(work, jobs))


# ------------------------------------------------------------------ score

def load_log() -> List[Dict[str, Any]]:
    return [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]


def score() -> Dict[str, Any]:
    rows = load_log()
    ok = [r for r in rows if not r.get("operational_failure")]
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for r in ok:
        by_case.setdefault(r["case_id"], []).append(r)

    # canonical reps only for A2 (rep 1 is the order-permutation diagnostic)
    per_case: Dict[str, Any] = {}
    for cid, rs in by_case.items():
        canon = [r for r in rs if not r["permuted_order"]]
        perm = [r for r in rs if r["permuted_order"]]
        truth = rs[0]["truth"]
        facts_n = sum(1 for k in rs[0]["nouls"] if k.startswith("fact_"))
        entry: Dict[str, Any] = {
            "truth": truth, "n_calls": len(rs), "n_canonical": len(canon),
            "n_permuted": len(perm), "n_facts": facts_n,
        }
        for name, group in (("canonical", canon), ("permuted", perm)):
            if not group:
                continue
            per_fact: Dict[str, List[float]] = {}
            for r in group:
                for k, v in r["nouls"].items():
                    if v is not None:
                        per_fact.setdefault(k, []).append(float(v))
            entry[f"per_fact_{name}"] = {
                k: {"mean": round(sum(v) / len(v), 4),
                    "sd": round((sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5, 4)
                    if len(v) > 1 else 0.0,
                    "n": len(v), "min": min(v), "max": max(v)}
                for k, v in per_fact.items()
            }
            coll = [float(r["nouls"]["collective_noul"]) for r in group
                    if r["nouls"].get("collective_noul") is not None]
            entry[f"collective_{name}"] = {
                "mean": round(sum(coll) / len(coll), 4) if coll else None,
                "min": min(coll) if coll else None,
                "max": max(coll) if coll else None,
                "n": len(coll),
            }
            choices = [r["choice"] for r in group if r.get("choice") is not None]
            entry[f"choice_{name}"] = {
                "true": sum(1 for x in choices if str(x).lower() == "true"),
                "false": sum(1 for x in choices if str(x).lower() == "false"),
                "other": [x for x in choices if str(x).lower() not in ("true", "false")],
                "n": len(choices),
            }
        per_case[cid] = entry

    # ---- A2 for Jev: per-fact noul sd, and verdict flip rate at tau ----
    sds = [v["sd"] for e in per_case.values() for v in e.get("per_fact_canonical", {}).values()]
    flip_at = {}
    for tau in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        n_flip = 0
        n_case = 0
        for cid, e in per_case.items():
            verdicts = []
            for r in [r for r in by_case[cid] if not r["permuted_order"]]:
                fs = [v for k, v in r["nouls"].items() if k.startswith("fact_")]
                fs = [f for f in fs if f is not None]
                if fs:
                    verdicts.append(min(fs) >= tau)
            if verdicts:
                n_case += 1
                if len(set(verdicts)) > 1:
                    n_flip += 1
        flip_at[tau] = {"n_cases": n_case, "n_flipping": n_flip,
                        "flip_rate": round(n_flip / n_case, 4) if n_case else None}

    # ---- tau sweep: A3 vs A4 for each gate design ----
    def sweep(minfn):
        out = {}
        for tau in [i / 20 for i in range(21)]:
            fa = ta = a_tot = u_tot = 0
            for cid, e in per_case.items():
                v = minfn(e, tau)
                if v is None:
                    continue
                if e["truth"] == "ANSWERABLE":
                    a_tot += 1
                    if not v:
                        fa += 1
                else:
                    u_tot += 1
                    if v:
                        ta += 1
            out[tau] = {
                "A3_false_abstain": fa, "A3_base": a_tot,
                "A3_rate": round(fa / a_tot, 4) if a_tot else None,
                "A4_false_accept": ta, "A4_base": u_tot,
                "A4_rate": round(ta / u_tot, 4) if u_tot else None,
            }
        return out

    def min_fact(e, tau):
        """answerable iff the min over REQUIRED-FACT nouls is >= tau.

        Only keys starting 'fact_' count. The collective noul is stored in the
        same dict, and fact-less cases (g059, n001-n006) have ONLY the
        collective there - including it would score them with a value that is
        not a fact judgment at all.
        """
        pf = {k: v for k, v in (e.get("per_fact_canonical") or {}).items()
              if k.startswith("fact_")}
        if not pf:
            return None
        return min(v["mean"] for v in pf.values()) >= tau

    def coll_noul(e, tau):
        c = e.get("collective_canonical") or {}
        return None if c.get("mean") is None else c["mean"] >= tau

    sweep_fact = sweep(min_fact)
    sweep_coll = sweep(coll_noul)

    # ---- choice form agreement with dataset label ----
    choice_conf = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for cid, e in per_case.items():
        ch = (e.get("choice_canonical") or {}).get("true", 0)
        tot = (e.get("choice_canonical") or {}).get("n", 0)
        if not tot:
            continue
        pred = ch > tot / 2
        truth = e["truth"] == "ANSWERABLE"
        key = ("TP" if (pred and truth) else "FP" if pred else
               "FN" if truth else "TN")
        choice_conf[key] += 1

    # ---- order sensitivity ----
    order_sens = {}
    for cid, e in per_case.items():
        if e["n_permuted"] and e.get("per_fact_canonical"):
            a = min(v["mean"] for v in e["per_fact_canonical"].values())
            b = min(v["mean"] for v in e["per_fact_permuted"].values())
            order_sens[cid] = round(abs(a - b), 4)

    return {
        "label": "jev_gate_step2",
        "judge_model": JUDGE_MODEL,
        "n_cases": len(per_case), "n_calls": len(rows),
        "operational_failures": len(rows) - len(ok),
        "failure_kinds": sorted({str(r["operational_failure"])[:40] for r in rows
                                 if r.get("operational_failure")}),
        "response_models_seen": sorted({(r.get("response_meta") or {}).get("response_id", "")[:8]
                                        for r in ok})[:1] or None,
        "A2_per_fact_sd": {
            "n_series": len(sds),
            "mean_sd": round(sum(sds) / len(sds), 4) if sds else None,
            "max_sd": max(sds) if sds else None,
            "pct_sd_gt_0.05": round(sum(1 for s in sds if s > 0.05) / len(sds), 4) if sds else None,
        },
        "A2_verdict_flip_by_tau": flip_at,
        "sweep_per_fact_min": sweep_fact,
        "sweep_collective_noul": sweep_coll,
        "choice_confusion_vs_label": choice_conf,
        "order_sensitivity_max_abs_delta": max(order_sens.values()) if order_sens else None,
        "order_sensitivity_cases_gt_0.1": sorted([c for c, d in order_sens.items() if d > 0.1]),
        "per_case": per_case,
    }


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "run", "score"), default="smoke")
    ap.add_argument("--only", default="")
    ap.add_argument("--reps", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "score":
        s = score()
        OUT.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in s.items() if k != "per_case"},
                         ensure_ascii=False, indent=1))
        return

    cases = load_cases()
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    if args.mode == "smoke":
        smoke = [c for c in cases if c["case_id"] in {"g012", "n001", "g072"}]
        run(smoke, args.reps or 3)
        s = score()
        print(json.dumps({k: v for k, v in s.items() if k != "per_case"},
                         ensure_ascii=False, indent=1))
        print("\nSMOKE COMPLETE - inspect before --mode run")
        return

    run(cases, args.reps or N_REPS, only=only)
    s = score()
    OUT.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "per_case"},
                     ensure_ascii=False, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

