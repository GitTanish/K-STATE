"""Re-judge the corrected dataset and compare against the frozen baseline.

The R3 label corrections changed the *judgment inputs* for exactly two cases:

  g055  required_facts 2 -> 3 (the Geron flip claim appended). Its frozen judge
        row scored the answer against only the old two facts, so it must be
        re-judged against the corrected set to be comparable.
  g059  answerable -> unanswerable. It leaves the answerable denominator; no
        judgment applies.
  g077  evidence-string only. No judgment input changed.

Everything else is byte-identical input, so their frozen rows stand.

Frozen baseline for comparison (same judge, same settings):
  evaluation/results/atomic_gen_norefine_enumerate_k20_2026-09-26.json
  full 0.6591 / macro 0.8352 over 44 answerable.

Run: .venv/Scripts/python.exe evaluation/suite/rejudge_r3_corrected.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
DS = ROOT / "evaluation" / "datasets" / "books_v2.json"
GEN = RESULTS / "gen_norefine_enumerate_k20_2026-09-26.json"
FROZEN_JUDGE = RESULTS / "atomic_gen_norefine_enumerate_k20_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"
REJUDGE = ["g055"]


def main() -> None:
    import atomic_fact_judge as afj

    ds = json.loads(DS.read_text(encoding="utf-8"))
    by = {c["id"]: c for c in ds["questions"]}
    gen = json.loads(GEN.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_JUDGE.read_text(encoding="utf-8"))
    _, facts_by_case = afj.load_labels()  # reads fact_manifest, not books_v2

    rows = {r["case_id"]: r for r in frozen["rows"] if r["arm"] == ARM}

    # ---- re-judge the case whose fact set changed --------------------------
    print("re-judging cases whose judgment inputs changed:")
    rejudged = {}
    for cid in REJUDGE:
        case = by[cid]
        new_facts = case.get("required_facts") or []
        old_n = rows[cid]["n_facts"]
        a = next(c["answers"][ARM] for c in gen["cases"] if c["case_id"] == cid)
        print(f"  {cid}: facts {old_n} -> {len(new_facts)}")
        print(f"    new fact set:")
        for f in new_facts:
            print(f"      - {f}")
        # judge with the project's own judge, same k and context setting.
        # Facts come from fact_anchors (which carry gold_chunk_ids for the
        # anchor_in_context attribution), not from the bare statement list.
        facts = [
            {
                "fact_id": g["fact_id"],
                "statement": next(s for s in new_facts if s),
                "gold_chunk_ids": sorted({
                    a["chunk_id"] for a in g.get("anchors", []) if a.get("chunk_id")
                }),
            }
            for g in case.get("fact_anchors", [])
        ]
        if not facts:
            print(f"    !! no fact_anchors for {cid}; cannot judge")
            continue
        out = afj.judge_case_arm(
            cid, ARM, a["answer"], [], a["question"], facts,
            frozen.get("k_samples", 3), a.get("refined_context", "")[:afj.MAX_CONTEXT_CHARS]
            if frozen.get("judged_with_context") else "",
        )
        rejudged[cid] = out
        print(f"    re-judged: coverage={out['fact_coverage']} "
              f"full={out['full_coverage']} unsup={out['unsupported_claim']}")
        print(f"    per-fact: " + ", ".join(
            f"{f['fact_id']}={f['state']}" for f in out["per_fact"]))
        print()

    # ---- assemble the corrected set ---------------------------------------
    cases = [c for c in ds["questions"] if c.get("answerability") == "answerable"]
    corrected = {}
    for c in cases:
        cid = c["id"]
        corrected[cid] = rejudged.get(cid) or rows.get(cid)

    missing = [c["id"] for c in cases if c["id"] not in corrected or corrected[c["id"]] is None]
    if missing:
        print("!! no judgment available for:", missing)

    before_ids = [c["id"] for c in json.loads(DS.read_text(encoding="utf-8"))["questions"]
                  if c.get("answerability") == "answerable"]
    # frozen baseline set = the 44 answerable in the pre-correction dataset
    frozen_ids = sorted(rows.keys())

    print("=" * 74)
    print("BEFORE / AFTER")
    print("=" * 74)

    def stats(ids, table):
        vals = [table[i] for i in ids if table.get(i)]
        n = len(vals)
        if not n:
            return None
        full = sum(1 for r in vals if r.get("full_coverage")) / n
        macro = sum(r["fact_coverage"] for r in vals) / n
        return n, full, macro

    b = stats(frozen_ids, rows)
    a = stats(sorted(corrected.keys()), corrected)

    print(f"  {'':16} {'n':>3} {'full':>9} {'macro':>9}")
    print(f"  {'frozen (44)':16} {b[0]:>3} {b[1]:>9.4f} {b[2]:>9.4f}")
    print(f"  {'corrected (43)':16} {a[0]:>3} {a[1]:>9.4f} {a[2]:>9.4f}")
    print(f"  {'delta':16} {a[0]-b[0]:>+3} {a[1]-b[1]:>+9.4f} {a[2]-b[2]:>+9.4f}")
    print()

    # ---- what moved, and why ----------------------------------------------
    print("  cases entering/leaving the answerable denominator:")
    left = sorted(set(frozen_ids) - set(corrected.keys()))
    entered = sorted(set(corrected.keys()) - set(frozen_ids))
    print(f"    left:   {left}  (g059: relabelled unanswerable)")
    print(f"    entered: {entered or 'none'}")
    changed = [cid for cid in sorted(corrected) if cid in rows
               and corrected[cid] and rows[cid]
               and corrected[cid].get("fact_coverage") != rows[cid].get("fact_coverage")]
    print(f"    re-judged with a different result: {changed}")
    for cid in changed:
        print(f"      {cid}: frozen coverage={rows[cid]['fact_coverage']:.4f} -> "
              f"corrected={corrected[cid]['fact_coverage']:.4f}")
    print()

    # ---- decompose the delta ----------------------------------------------
    print("  decomposition of the full-coverage delta:")
    b_full = sum(1 for i in frozen_ids if rows.get(i, {}).get("full_coverage"))
    a_full = sum(1 for i in corrected if corrected[i] and corrected[i].get("full_coverage"))
    print(f"    frozen:    {b_full}/{b[0]} = {b_full/b[0]:.4f}")
    print(f"    corrected: {a_full}/{a[0]} = {a_full/a[0]:.4f}")
    g059_was_full = rows.get("g059", {}).get("full_coverage")
    print(f"    g059 (removed from denominator) was full={g059_was_full}")
    g055_was = rows.get("g055", {}).get("full_coverage")
    g055_now = corrected.get("g055", {}).get("full_coverage")
    print(f"    g055 (re-judged, 2 -> 3 facts) full: {g055_was} -> {g055_now}")
    if not g055_was and g055_now:
        print("      -> g055 GAINED full coverage (the appended Geron fact was "
              "already conveyed by the answer)")
    elif g055_was and not g055_now:
        print("      -> g055 LOST full coverage (the appended Geron fact is not "
              "conveyed - the answer only covers the Goodfellow half)")
    print()

    out = RESULTS / "r3_rejudged_metrics.json"
    out.write_text(json.dumps({
        "frozen": {"n": b[0], "full": round(b[1], 4), "macro": round(b[2], 4)},
        "corrected": {"n": a[0], "full": round(a[1], 4), "macro": round(a[2], 4)},
        "left_denominator": left,
        "rejudged_cases": changed,
        "rejudged_rows": rejudged,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
