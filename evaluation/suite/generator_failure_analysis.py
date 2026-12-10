"""Identify and characterise the generator failures (anchor in context, fact not conveyed).

Classification, matching EVALUATION.md 8.7:
  generator failure : anchor_in_context == True  AND state != 'supported'
  retriever omission: anchor_in_context == False AND state != 'supported'
  conveyed anyway   : anchor_in_context == False AND state == 'supported'

Run: .venv/Scripts/python.exe evaluation/suite/generator_failure_analysis.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ARMS = [
    ("nemotron-550b enumerate (best)",
     "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json",
     "corrective_prioritized_norefine_enumerate"),
    ("gpt-oss-20b enumerate",
     "atomic_gen_gptoss20b_norefine_enumerate_k20_2026-10-07.json",
     "corrective_prioritized_norefine_enumerate"),
    ("gpt-4o-mini enumerate (frozen)",
     "atomic_gen_norefine_enumerate_k20_2026-09-26.json",
     "corrective_prioritized_norefine_enumerate"),
]


def main() -> None:
    man = json.loads((ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8"))
    stmt = {}
    cat = {}
    for case in man["cases"]:
        for f in case.get("required_facts") or []:
            stmt[f["fact_id"]] = f["statement"]
        cat[case["case_id"]] = case.get("case_type")

    for label, fname, arm in ARMS:
        path = ROOT / "evaluation" / "results" / fname
        if not path.exists():
            print(f"\n== {label}: MISSING {fname}")
            continue
        rep = json.loads(path.read_text(encoding="utf-8"))
        rows = [r for r in rep["rows"] if r["arm"] == arm]

        buckets = Counter()
        gen, ret, any_way = [], [], []
        for r in rows:
            for f in r.get("per_fact") or []:
                anc = bool(f.get("anchor_in_context"))
                sup = f.get("state") == "supported"
                key = ("anchor_in" if anc else "anchor_absent") + "/" + ("sup" if sup else "missing")
                buckets[key] += 1
                if not sup and anc:
                    gen.append((r["case_id"], f["fact_id"]))
                elif not sup and not anc:
                    ret.append((r["case_id"], f["fact_id"]))
                elif sup and not anc:
                    any_way.append((r["case_id"], f["fact_id"]))

        total = sum(buckets.values())
        print(f"\n{'='*72}\n{label}   (n_facts={total})\n{'='*72}")
        for k in sorted(buckets):
            print(f"  {k:28} {buckets[k]:4}  {buckets[k]/total:6.1%}")
        failed = buckets["anchor_in/missing"] + buckets["anchor_absent/missing"]
        if failed:
            print(f"\n  of {failed} failed facts: {buckets['anchor_in/missing']} generator "
                  f"({buckets['anchor_in/missing']/failed:.1%}), "
                  f"{buckets['anchor_absent/missing']} retriever "
                  f"({buckets['anchor_absent/missing']/failed:.1%})")
        print(f"\n  GENERATOR FAILURES ({len(gen)}):")
        for cid, fid in gen:
            print(f"    {cid} [{cat.get(cid,'?'):>22}] {fid}: {stmt.get(fid,'?')[:88]}")
        if ret:
            print(f"\n  RETRIEVER OMISSIONS ({len(ret)}):")
            for cid, fid in ret:
                print(f"    {cid} [{cat.get(cid,'?'):>22}] {fid}: {stmt.get(fid,'?')[:88]}")


if __name__ == "__main__":
    main()
