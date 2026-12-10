"""Dump the 8 unsupported cases for evidence-level adjudication.

The atomic judge flags 8/44 answers as asserting a claim the retrieved context
does not support. This dumps each answer beside the evidence it was generated
from, so a reader can classify the disputed content:
  factual addition | inference beyond text | contradiction | evaluation artefact

No judge adjudicates. This is for reading.

Run: .venv/Scripts/python.exe evaluation/suite/dump_unsupported_cases.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
ARM = "corrective_prioritized_norefine_enumerate"


def main() -> None:
    exp = json.loads((RESULTS / "claim_removal_corrected_2026-10-07.json").read_text(encoding="utf-8"))
    frozen = json.loads((RESULTS / "atomic_gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))
    gen = json.loads((RESULTS / "gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))

    f_rows = {r["case_id"]: r for r in frozen["rows"] if r["arm"] == ARM}
    m_rows = exp["scores"]["original"]
    cases = {c["case_id"]: c for c in gen["cases"]}

    unsup = sorted(cid for cid, r in m_rows.items() if r and r.get("unsupported_claim") == "yes")
    print(f"unsupported cases in my run: {len(unsup)} -> {unsup}")
    f_unsup = sorted(c for c, r in f_rows.items() if r.get("unsupported_claim") == "yes")
    print(f"unsupported cases in frozen:  {len(f_unsup)} -> {f_unsup}")
    print(f"in both: {sorted(set(unsup) & set(f_unsup))}")
    print()

    for cid in unsup:
        case = cases[cid]
        a = case["answers"][ARM]
        m = m_rows.get(cid) or {}
        f = f_rows.get(cid, {})
        print("#" * 96)
        print(f"# {cid}  [{case.get('category')}]")
        print("#" * 96)
        print(f"Q: {a.get('question') or case.get('question','')}")
        print()
        print("ANSWER:")
        print(a.get("answer", ""))
        print()
        print(f"atomic (mine)   : coverage={m.get('fact_coverage')} unsup={m.get('unsupported_claim')} "
              f"contra={m.get('contradicts_context')}")
        print(f"atomic (frozen) : coverage={f.get('fact_coverage')} unsup={f.get('unsupported_claim')} "
              f"contra={f.get('contradicts_context')}")
        print()
        print("REQUIRED FACTS:")
        for fact in case.get("required_facts") or []:
            print(f"  - {fact}")
        print()
        print("EVIDENCE:")
        print("-" * 96)
        print((a.get("refined_context") or "")[:2600])
        print("-" * 96)
        print()


if __name__ == "__main__":
    main()
