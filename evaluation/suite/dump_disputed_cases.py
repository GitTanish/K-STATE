"""Dump the disputed cases for manual, evidence-level adjudication.

For each case: the question, the sentence the sentence-judge wanted removed, the
retrieved evidence, and both judges' verdicts. NO JUDGE IS ASKED TO ADJUDICATE -
the point is for a human reader to decide which verdict the evidence supports.

Cases: the six where the sentence judge and the atomic judge disagree
(g013, g049, g056, g060, g064, g065), then g016, g055, g058, g075, g083.

Run: .venv/Scripts/python.exe evaluation/suite/dump_disputed_cases.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
ARM = "corrective_prioritized_norefine_enumerate"

DISPUTED = ["g013", "g049", "g056", "g060", "g064", "g065"]
ALSO = ["g016", "g055", "g058", "g075", "g083"]


def main() -> None:
    exp = json.loads((RESULTS / "claim_removal_corrected_2026-10-07.json").read_text(encoding="utf-8"))
    atomic_frozen = json.loads((RESULTS / "atomic_gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))
    atomic_rows = {r["case_id"]: r for r in atomic_frozen["rows"] if r["arm"] == ARM}
    mine = exp["scores"]["original"]

    props = exp["proposals"]
    cases = {c["case_id"]: c for c in json.loads((RESULTS / "gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))["cases"]}

    print("=" * 100)
    print("DISPUTED CASES FOR EVIDENCE-LEVEL ADJUDICATION")
    print("=" * 100)

    for cid in DISPUTED + ALSO:
        if cid not in props:
            continue
        p = props[cid]
        sents = p["sentences"]
        verd = {int(k): v for k, v in p["verdicts"].items()}
        case = cases[cid]
        a = case["answers"][ARM]
        atomic_m = mine.get(cid) or {}
        atomic_f = atomic_rows.get(cid, {})

        disputed = [i for i, v in verd.items() if v in ("MISSING", "CONTRADICTED", "PARTIAL")]

        print()
        print("#" * 100)
        print(f"# {cid}   [{case.get('category')}]")
        print("#" * 100)
        print(f"QUESTION: {a.get('question') or case.get('question','')}")
        print()
        print(f"SENTENCE-JUDGE verdicts: " + str({v: list(verd.values()).count(v) for v in set(verd.values())}))
        print(f"ATOMIC JUDGE (my run): coverage={atomic_m.get('fact_coverage')} "
              f"full={atomic_m.get('full_coverage')} unsup={atomic_m.get('unsupported_claim')} "
              f"contra={atomic_m.get('contradicts_context')}")
        print(f"ATOMIC JUDGE (frozen): coverage={atomic_f.get('fact_coverage')} "
              f"unsup={atomic_f.get('unsupported_claim')} contra={atomic_f.get('contradicts_context')}")
        print()
        if disputed:
            print("DISPUTED SENTENCES:")
            for i in disputed:
                print(f"  [{i}] ({verd[i]})")
                print(f"      {sents[i]}")
            print()
        else:
            print("DISPUTED SENTENCES: none (all SUPPORTED or PARTIAL only)")
            print()

        # Required facts, so the reader knows what SHOULD be there
        facts = case.get("required_facts") or []
        if facts:
            print("REQUIRED FACTS:")
            for f in facts:
                print(f"  - {f}")
            print()

        print("RETRIEVED EVIDENCE (the context the answer was generated from):")
        print("-" * 100)
        print((a.get("refined_context") or "")[:3000])
        print("-" * 100)


if __name__ == "__main__":
    main()
