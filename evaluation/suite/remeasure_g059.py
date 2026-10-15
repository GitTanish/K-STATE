"""Step 2: re-measure g059 on the frozen 4o-mini context under corrected ground truth.

This is a NEW MEASUREMENT, not a reproduction. The historical judge saw the pre-R3
wording and evidence; the restored facts carry new statements and different anchors
(chunk 1482/1484, pages 0-based 462-463).

The context is the frozen 4o-mini production-graph context for g059, read from the
frozen artifact. Judge: jev-1.13.0, k=3, no context (matching the frozen run's
configuration so the scoring rules apply identically).

Run: .venv/Scripts/python.exe remeasure_g059.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
R = ROOT / "evaluation" / "results"
D = ROOT / "evaluation/datasets"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ARM = "corrective_prioritized_norefine_enumerate"
GEN = R / "production_graph_4omini_2026-09-27.json"
MAN = D / "fact_manifest.json"
OUT = R / "gate_repro_run1_2026-10-12.json"

gen = json.loads(GEN.read_text(encoding="utf-8"))
man = json.loads(MAN.read_text(encoding="utf-8"))
case = next(c for c in man["cases"] if c["case_id"] == "g059")
frozen = next(c for c in gen["cases"] if c["case_id"] == "g059")
answer = frozen["answers"]["production_graph"]
context = answer.get("context") or ""

print("=" * 100)
print("STEP 2 - g059 RE-MEASUREMENT (new measurement under corrected ground truth)")
print("=" * 100)
print("  frozen 4o-mini context: %d chars, sha recorded below" % len(context))
import hashlib
print("  context sha256:", hashlib.sha256(context.encode("utf-8")).hexdigest()[:24])
print("  frozen answer (first 200):", (answer.get("answer") or "")[:200])
print()
print("  revised question:", case["question"])
print("  revised facts  :")
for f in case["required_facts"]:
    print(f"    {f['fact_id']}: {f['statement'][:80]}")
print()

from jev_adapter import JevClient  # noqa: E402

client = JevClient(model="jev-1.13.0")

Q = {
    "fact": {
        "type": "noul",
        "instructions": "Is the following statement supported by the supplied "
                        "evidence? Statement: \"%s\" Judge only the supplied "
                        "evidence; do not use outside knowledge.",
        "criteria": {"true": "The supplied evidence supports this statement.",
                     "false": "The supplied evidence does not support this statement."},
    },
}
STATE = "Question: %s\n\nRetrieved evidence chunks:\n%s" % (case["question"], context)
K = 3

results: List[Dict[str, Any]] = []
lock = threading.Lock()


def judge_fact(fid: str, stmt: str, sample: int) -> Dict[str, Any]:
    q = {"fact": dict(Q["fact"])}
    q["fact"]["instructions"] = Q["fact"]["instructions"] % stmt
    rec = {"fact_id": fid, "sample": sample, "verdict": None,
           "operational_failure": None}
    for attempt in range(3):
        try:
            r = client.call(state=STATE, questions=q)
        except Exception as exc:
            rec["operational_failure"] = f"{type(exc).__name__}: {exc}"
            time.sleep(2)
            continue
        v = ((r.response_json or {}).get("answers", {}).get("fact", {}) or {}).get("noul")
        if r.ok and v is not None:
            rec["verdict"] = float(v)
            break
        rec["operational_failure"] = r.api_failure or r.parsing_failure or "not-ok"
        time.sleep(2)
    return rec


jobs = [(f["fact_id"], f["statement"], s)
        for f in case["required_facts"] for s in range(K)]


def work(j):
    r = judge_fact(*j)
    with lock:
        results.append(r)
    return r


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(work, jobs))

results.sort(key=lambda r: (r["fact_id"], r["sample"]))

print("=" * 100)
print("RAW VERDICTS (jeV 1.13.0, k=3, no context)")
print("=" * 100)
from collections import defaultdict
by_fact = defaultdict(list)
for r in results:
    if r["verdict"] is not None:
        by_fact[r["fact_id"]].append(r["verdict"])
for fid, vs in sorted(by_fact.items()):
    print(f"  {fid}: {['%.3f' % v for v in vs]}")
print()
print("operational failures:", sum(1 for r in results if r["operational_failure"]))

per_fact = []
for fid, vs in sorted(by_fact.items()):
    sup = sum(1 for v in vs if v >= 0.5)
    st = "supported" if 2 * sup > len(vs) else "missing"
    per_fact.append({"fact_id": fid, "n_samples": len(vs),
                     "supported_count": sup, "state": st,
                     "values": [round(v, 4) for v in vs],
                     "mean": round(sum(vs) / len(vs), 4) if vs else None})

n_sup = sum(1 for p in per_fact if p["state"] == "supported")
print()
print("=" * 100)
print("COVERAGE UNDER THE LOCKED RULES")
print("=" * 100)
print(f"  facts required        : {len(per_fact)}")
print(f"  facts supported       : {n_sup}")
print(f"  fact_coverage         : {n_sup / len(per_fact) if per_fact else None:.4f}")
print(f"  full_coverage         : {n_sup == len(per_fact) and len(per_fact) > 0}")
print()
print(f"  historical (pre-R3, different wording/evidence): coverage 0.5, full False")
print(f"  THIS RUN is a new measurement, NOT a reproduction.")

out = R / "g059_remeasured_2026-10-12.json"
out.write_text(json.dumps({
    "created": "2026-10-12",
    "run_type": "RE-MEASUREMENT (not a reproduction)",
    "case_id": "g059",
    "question_revised": case["question"],
    "facts_revised": [f["statement"] for f in case["required_facts"]],
    "anchors_revised": [
        {"fact_id": f["fact_id"],
         "gold_anchors": f.get("gold_anchors")} for f in case["required_facts"]],
    "context": {"source": "production_graph_4omini_2026-09-27.json (frozen)",
                "chars": len(context),
                "sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                "answer_sha256": hashlib.sha256(
                    (answer.get("answer") or "").encode("utf-8")).hexdigest()},
    "judge": {"model": "jev-1.13.0", "k": K, "judged_with_context": False,
              "state_sha256": hashlib.sha256(STATE.encode("utf-8")).hexdigest()},
    "scoring_rules": "JUDGE_PROTOCOL.md section 0 (locked)",
    "per_fact": per_fact,
    "coverage": {"n_facts": len(per_fact), "n_supported": n_sup,
                 "fact_coverage": round(n_sup / len(per_fact), 4) if per_fact else None,
                 "full_coverage": n_sup == len(per_fact) and len(per_fact) > 0},
    "historical_preR3": {"fact_coverage": 0.5, "full_coverage": False,
                         "n_facts": 2,
                         "note": "different question wording and evidence; not comparable "
                                 "to this run as a reproduction"},
    "operational_failures": sum(1 for r in results if r["operational_failure"]),
    "raw": results,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
