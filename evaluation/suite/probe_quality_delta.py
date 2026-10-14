"""Fork condition 3: paired quality delta, atomic judge k=3 with context.

Builds an atomic_fact_judge artifact carrying BOTH arms on the same 8 frozen
contexts - arm1_cite (citation prompt) and arm1_ctrl (standard enumerate) - so the
delta is measured in ONE run, not against a reused baseline.

Run: .venv/Scripts/python.exe probe_quality_delta.py --build   (then judge)
     .venv/Scripts/python.exe probe_quality_delta.py --compare
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
CTX = R / "gate_repro_contexts.json"
GEN = R / "citation_probe_gen_2026-10-12.calls.jsonl"
ART = R / "citation_probe_quality_artifact.json"
PRE = ROOT / "evaluation/datasets/citation_probe_prereg_2026-10-12.json"


def build() -> None:
    pre = json.loads(PRE.read_text(encoding="utf-8"))
    ctx = json.loads(CTX.read_text(encoding="utf-8"))
    man = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
    mf = {c["case_id"]: c["required_facts"] for c in man["cases"]}
    questions = {c["case_id"]: c for c in ctx["cases"]}

    gens = [json.loads(l) for l in GEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid: Dict[str, Dict[str, Any]] = {}
    for g in gens:
        if g.get("answer_valid"):
            valid[g["slot"]] = g          # last valid wins

    cases = []
    for cid in pre["arm1"]["cases"]:
        cite = valid.get(f"arm1_cite::{cid}")
        ctrl = valid.get(f"arm1_ctrl::{cid}")
        if not (cite and ctrl):
            print(f"  skip {cid}: cite={bool(cite)} ctrl={bool(ctrl)}")
            continue
        facts = [f["statement"] for f in mf.get(cid, [])]
        cases.append({
            "case_id": cid,
            "question": questions[cid]["question"],
            "answerability": questions[cid]["truth"],
            "required_facts": facts,
            "reference_answer": questions[cid].get("reference_answer", ""),
            "context": ctx["contexts"][cid]["text"],
            "answers": {
                "citation_arm": {"arm": "citation_arm", "question": cite["question"],
                                 "answer": cite["answer"], "context": ctx["contexts"][cid]["text"]},
                "control_arm": {"arm": "control_arm", "question": ctrl["question"],
                                "answer": ctrl["answer"], "context": ctx["contexts"][cid]["text"]},
            },
        })
    ART.write_text(json.dumps({"mode": "citation_probe_quality_delta",
                               "cases": cases}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"built {ART} with {len(cases)} paired cases")
    print("run: .venv/Scripts/python.exe evaluation/suite/atomic_fact_judge.py "
          "--artifacts citation_probe_quality_artifact.json --k 3")


def compare() -> None:
    import re
    import subprocess
    out = R / "atomic_citation_probe_quality_artifact.json"
    if not out.exists():
        subprocess.run([".venv/Scripts/python.exe",
                        "evaluation/suite/atomic_fact_judge.py",
                        "--artifacts", "citation_probe_quality_artifact.json",
                        "--k", "3"], check=True)
    d = json.loads(out.read_text(encoding="utf-8"))
    per: Dict[str, Dict[str, list]] = {}
    for r in d["rows"]:
        per.setdefault(r["arm"], {}).setdefault("full", [])
        per[r["arm"]].setdefault("cov", [])
        per[r["arm"]]["full"].append(1 if r["full_coverage"] else 0)
        per[r["arm"]]["cov"].append(r["fact_coverage"])
    res = {}
    for arm, v in per.items():
        res[arm] = {"n": len(v["full"]),
                    "full": round(sum(v["full"]) / len(v["full"]), 4),
                    "macro": round(sum(v["cov"]) / len(v["cov"]), 4)}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if {"citation_arm", "control_arm"} <= set(res):
        df = res["citation_arm"]["full"] - res["control_arm"]["full"]
        dm = res["citation_arm"]["macro"] - res["control_arm"]["macro"]
        print(f"\ndelta full  {df:+.4f}  (fork bar: within +/-0.05)")
        print(f"delta macro {dm:+.4f}")
        print(f"verdict      {'PASS' if abs(df) <= 0.05 and abs(dm) <= 0.05 else 'FAIL'}")


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    else:
        compare()
