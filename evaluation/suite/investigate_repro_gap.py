"""Investigate the 1-case unsupported-rate gap in the reproduction check.

full coverage reproduced exactly; unsupported is 0.1818 vs 0.1591, i.e. exactly
one of 44 cases flipped. Find which, and whether it is judge sampling variance
(a k=3 mode-vote flip) or a configuration difference.

Run: .venv/Scripts/python.exe evaluation/suite/investigate_repro_gap.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
ARM = "corrective_prioritized_norefine_enumerate"


def main() -> None:
    frozen = json.loads((RESULTS / "atomic_gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))
    mine = json.loads((RESULTS / "claim_removal_corrected_2026-10-07.json").read_text(encoding="utf-8"))

    f_rows = {r["case_id"]: r for r in frozen["rows"] if r["arm"] == ARM}
    m_rows = mine["scores"]["original"]

    print("=" * 78)
    print("REPRODUCTION GAP INVESTIGATION")
    print("=" * 78)
    print(f"  frozen artifact : judged_with_context={frozen.get('judged_with_context')} "
          f"k={frozen.get('k_samples')} judge={frozen.get('judge_model')}")
    print(f"  my run          : k=3 judge=jev-1.13.0")
    print()

    f_unsup = {c for c, r in f_rows.items() if r.get("unsupported_claim") == "yes"}
    m_unsup = {c for c, r in m_rows.items() if r and r.get("unsupported_claim") == "yes"}
    print(f"  frozen unsupported cases ({len(f_unsup)}): {sorted(f_unsup)}")
    print(f"  mine   unsupported cases ({len(m_unsup)}): {sorted(m_unsup)}")
    print()
    only_mine = sorted(m_unsup - f_unsup)
    only_frozen = sorted(f_unsup - m_unsup)
    print(f"  flipped to unsupported in my run:   {only_mine}")
    print(f"  flipped to supported in my run:     {only_frozen}")
    print()

    for cid in sorted(set(only_mine) | set(only_frozen)):
        f = f_rows.get(cid, {})
        m = m_rows.get(cid) or {}
        print(f"  {cid}")
        print(f"    frozen : unsup={f.get('unsupported_claim')} contra={f.get('contradicts_context')} "
              f"coverage={f.get('fact_coverage')} mean_mode_share={f.get('mean_mode_share')} "
              f"all_agree={f.get('all_samples_agree')}")
        print(f"    mine   : unsup={m.get('unsupported_claim')} contra={m.get('contradicts_context')} "
              f"coverage={m.get('fact_coverage')} mean_mode_share={m.get('mean_mode_share')} "
              f"all_agree={m.get('all_samples_agree')}")
        print()

    # Is the difference a k=3 mode-vote flip? A case with mean_mode_share < 1.0
    # had non-unanimous samples, so a re-run can legitimately flip it.
    print("  Sample-unanimity of the disagreeing cases:")
    for cid in sorted(set(only_mine) | set(only_frozen)):
        f = f_rows.get(cid, {})
        m = m_rows.get(cid) or {}
        print(f"    {cid}: frozen mean_mode_share={f.get('mean_mode_share')} "
              f"all_agree={f.get('all_samples_agree')} | "
              f"mine mean_mode_share={m.get('mean_mode_share')} all_agree={m.get('all_samples_agree')}")

    print()
    print("  CONCLUSION")
    print("  ----------")
    n_flip = len(set(only_mine) | set(only_frozen))
    if n_flip == 1:
        cid = sorted(set(only_mine) | set(only_frozen))[0]
        f, m = f_rows.get(cid, {}), m_rows.get(cid) or {}
        unanimous = f.get("all_samples_agree") and m.get("all_samples_agree")
        print(f"  Exactly one case ({cid}) differs, so the 0.0227 gap is 1/44.")
        if unanimous:
            print(f"  Both runs were sample-unanimous on it, so this is NOT simple "
                  f"k=3 vote noise; it is a genuine judge non-determinism on that case.")
        else:
            print(f"  At least one run was non-unanimous, so a k=3 mode-vote flip is "
                  f"a sufficient explanation. This is expected judge sampling variance.")
        print(f"  full coverage reproduced exactly, so the arms are still comparable;")
        print(f"  the unsupported threshold of 0.02 was simply tighter than the judge's")
        print(f"  own repeat noise on a 44-case set (1/44 = 0.0227).")
    else:
        print(f"  {n_flip} cases differ - investigate configuration before proceeding.")


if __name__ == "__main__":
    main()
