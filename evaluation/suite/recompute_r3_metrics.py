"""Recompute affected metrics after the R3 label corrections.

Before/after for the frozen 4o-mini baseline, driven off the corrected dataset.
Nothing is regenerated - only the denominators and the per-case attributions move.

  g059  answerable -> unanswerable  (removes 1 answerable case + 2 facts)
  g055  conceptual_synthesis -> cross_document (category move only)
  g077  expected_evidence replaced (no metric effect)

Run: .venv/Scripts/python.exe evaluation/suite/recompute_r3_metrics.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DS = ROOT / "evaluation" / "datasets" / "books_v2.json"
BAK = ROOT / "evaluation" / "datasets" / "books_v2.json.bak_r3"
JUDGE = ROOT / "evaluation" / "results" / "atomic_gen_norefine_enumerate_k20_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"

# R3 adjudication: clean generator failures after hand adjudication
CLEAN_GF = {"g054-f01", "g062-f03", "g069-f02", "g076-f01", "g083-f02"}
DATASET_CONFOUNDED = {"g055-f02", "g059-f02"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    before_ds = load(BAK)
    after_ds = load(DS)
    judge = load(JUDGE)

    rows = {r["case_id"]: r for r in judge["rows"] if r["arm"] == ARM}

    print("=" * 74)
    print("BEFORE / AFTER — R3 label corrections")
    print("=" * 74)

    for label, ds in (("BEFORE", before_ds), ("AFTER", after_ds)):
        cases = ds["questions"]
        ans = [c for c in cases if c.get("answerability") == "answerable"]
        una = [c for c in cases if c.get("answerability") == "unanswerable"]
        cats = Counter(c.get("category") for c in ans)
        print(f"\n  {label}")
        print(f"    cases              {len(cases)}")
        print(f"    answerable         {len(ans)}")
        print(f"    unanswerable       {len(una)}")
        print(f"    categories         {dict(cats)}")

        scored = [rows[c["id"]] for c in ans if c["id"] in rows]
        if scored:
            full = sum(1 for r in scored if r.get("full_coverage")) / len(scored)
            macro = sum(r["fact_coverage"] for r in scored) / len(scored)
            print(f"    full coverage      {full:.4f}   (n={len(scored)})")
            print(f"    macro coverage     {macro:.4f}")

    # ---- generator-failure accounting ------------------------------------
    print()
    print("=" * 74)
    print("GENERATOR-FAILURE ACCOUNTING")
    print("=" * 74)
    adj = load(ROOT / "evaluation" / "results" / "unprompted_fact_adjudication_2026-10-07.json")
    drop = {f for f, v in adj["verdicts"].items() if v.get("v") in ("unprompted", "borderline")}

    as_scored = []
    for cid, r in rows.items():
        for f in r.get("per_fact", []):
            if f.get("anchor_in_context") and f.get("state") == "missing":
                as_scored.append(f["fact_id"])

    print(f"  as-scored (historical, unchanged)      {len(as_scored)}")
    step1 = [f for f in as_scored if f not in drop]
    print(f"  after 12-fact adjudication             {len(step1)}")

    # hand adjudication of that set
    hand_removed = {"g005-f01", "g010-f02", "g067-f01"}
    hand_genuine = [f for f in step1 if f not in hand_removed]
    print(f"  after hand adjudication (pre-R3)       {len(hand_genuine)}")

    # R3: remove g005 (done above), restore g083-f02 which the drop-set excluded
    r3 = [f for f in hand_genuine if f != "g083-f02"]
    if "g083-f02" in as_scored:
        r3.append("g083-f02")
    r3 = sorted(set(r3))
    clean = sorted(CLEAN_GF & set(r3))
    confounded = sorted(DATASET_CONFOUNDED & set(r3))

    print(f"  R3 corrected                           {len(r3)}")
    print(f"    clean                                {len(clean)}  {clean}")
    print(f"    dataset-confounded                   {len(confounded)}  {confounded}")

    # retriever omissions
    retr = []
    for cid, r in rows.items():
        for f in r.get("per_fact", []):
            if not f.get("anchor_in_context") and f.get("state") == "missing":
                retr.append(f["fact_id"])
    print(f"  retriever omissions                    {len(retr)}  {sorted(retr)}")

    print()
    print("  NOTE: g083-f01 is a retriever omission (anchor absent), not counted above.")
    print("  Benchmark figures are unchanged; these are proposed for review.")


if __name__ == "__main__":
    main()
