"""Post-generation claim gate: measure the cost of refusing unfaithful answers.

The frozen baseline judged WITH context gives per-case unsupported_claim and
contradicts_context. This computes what coverage survives if the system refuses
every answer that asserts an unsupported claim.

Run: .venv/Scripts/python.exe evaluation/suite/postgeneration_gate_analysis.py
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
    import statistics as st

    sets = [
        ("gpt-4o-mini (frozen baseline)", "atomic_gen_norefine_enumerate_k20_2026-09-26.json"),
        ("nemotron-550b", "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json"),
    ]

    for label, jf in sets:
        p = RESULTS / jf
        if not p.exists():
            print(f"\n{label}: missing")
            continue
        rep = json.loads(p.read_text(encoding="utf-8"))
        rows = [r for r in rep["rows"] if r["arm"] == ARM]
        if not rep.get("judged_with_context"):
            print(f"\n{label}: NOT judged with context - rerun with --include-context")
            continue

        n = len(rows)
        unfaithful = [r for r in rows if r.get("unsupported_claim") == "yes"]
        contradicted = [r for r in rows if r.get("contradicts_context") == "yes"]
        clean = [r for r in rows if r.get("unsupported_claim") != "yes"]

        # coverage as-is vs after refusing unfaithful
        full_as_is = sum(1 for r in rows if r["fact_coverage"] >= 0.999)
        full_clean = sum(1 for r in clean if r["fact_coverage"] >= 0.999)
        macro_as_is = st.mean([r["fact_coverage"] for r in rows])
        macro_clean = st.mean([r["fact_coverage"] for r in clean]) if clean else 0.0

        print("=" * 78)
        print(label)
        print("=" * 78)
        print(f"  cases:                    {n}")
        print(f"  unfaithful (unsup claim): {len(unfaithful)} = {len(unfaithful)/n:.1%}")
        print(f"  contradicted:             {len(contradicted)} = {len(contradicted)/n:.1%}")
        print()
        print(f"  {'':22} {'as-is':>10} {'after gate':>12} {'delta':>10}")
        print(f"  {'-'*54}")
        print(f"  {'full coverage':22} {full_as_is/n:>10.4f} {full_clean/n:>12.4f} {(full_clean-full_as_is)/n:>+10.4f}")
        print(f"  {'macro coverage':22} {macro_as_is:>10.4f} {macro_clean:>12.4f} {macro_clean-macro_as_is:>+10.4f}")
        print(f"  {'cases answered':22} {n:>10} {len(clean):>12} {len(clean)-n:>+10}")
        print()
        if unfaithful:
            print("  Refused cases (unfaithful):")
            for r in sorted(unfaithful, key=lambda x: x["case_id"]):
                print(f"    {r['case_id']}  coverage={r['fact_coverage']:.3f}  "
                      f"unsup={r['unsupported_claim']} contra={r['contradicts_context']}")
        print()

        # What the gate catches that coverage alone misses
        lost_truth = [r for r in unfaithful if r["fact_coverage"] >= 0.999]
        print(f"  Cases the gate refuses that were FULLY covered: {len(lost_truth)}")
        print(f"    -> {'those are the real cost of the gate' if lost_truth else 'gate costs nothing in coverage'}")
        for r in lost_truth:
            print(f"       {r['case_id']}: fully covered but asserts unsupported content")
        print()


if __name__ == "__main__":
    main()
