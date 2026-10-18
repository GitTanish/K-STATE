"""Is under-generation systemic? Answer length vs per-case fact coverage.

A "short answer that drops required facts" is invisible to fact_coverage, which
records only which facts landed. g010 (89 chars, 1 required fact, 0 covered) is
the motivating case. This measures whether that shape recurs.

Run: .venv/Scripts/python.exe evaluation/suite/generator_length_analysis.py
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
SETS = [
    ("gpt-4o-mini (frozen)", "gen_norefine_enumerate_k20_2026-09-26.json",
     "atomic_gen_norefine_enumerate_k20_2026-09-26.json", "corrective_prioritized_norefine_enumerate"),
    ("nemotron-550b", "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json",
     "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", "corrective_prioritized_norefine_enumerate"),
]
ARM = "corrective_prioritized_norefine_enumerate"


def main() -> None:
    for label, genf, judf, arm in SETS:
        gp, jp = R / genf, R / judf
        if not gp.exists() or not jp.exists():
            print(f"\n== {label}: missing artifacts")
            continue
        gen = json.loads(gp.read_text(encoding="utf-8"))
        jud = json.loads(jp.read_text(encoding="utf-8"))
        cov = {r["case_id"]: r["fact_coverage"] for r in jud["rows"] if r["arm"] == ARM}
        nfact = {r["case_id"]: r["n_facts"] for r in jud["rows"] if r["arm"] == ARM}
        agree = {r["case_id"]: r.get("mean_mode_share") for r in jud["rows"] if r["arm"] == ARM}

        rows = []
        for c in gen["cases"]:
            if c.get("answerability") != "answerable":
                continue
            a = (c.get("answers") or {}).get(arm) or {}
            ans = a.get("answer") or ""
            cid = c["case_id"]
            if cid not in cov or not ans:
                continue
            rows.append((cid, len(ans), cov[cid], nfact[cid], agree.get(cid)))

        lens = [r[1] for r in rows]
        print("=" * 78)
        print(f"{label}   n={len(rows)} answerable cases")
        print("=" * 78)
        print(f"  answer chars: min {min(lens)}  p25 {sorted(lens)[len(lens)//4]}  "
              f"median {int(st.median(lens))}  p75 {sorted(lens)[3*len(lens)//4]}  max {max(lens)}")

        full = [r for r in rows if r[2] >= 0.999]
        part = [r for r in rows if 0 < r[2] < 0.999]
        zero = [r for r in rows if r[2] <= 0.0]
        print(f"\n  full coverage (1.000): {len(full):2}  median len {int(st.median([r[1] for r in full]))}")
        print(f"  partial           : {len(part):2}  median len {int(st.median([r[1] for r in part])) if part else 0}")
        print(f"  zero coverage     : {len(zero):2}  median len {int(st.median([r[1] for r in zero])) if zero else 0}")

        # is a short answer predictive of dropping facts?
        short = [r for r in rows if r[1] < st.median(lens)]
        long_ = [r for r in rows if r[1] >= st.median(lens)]
        print(f"\n  below-median length (n={len(short)}): mean coverage {st.mean([r[2] for r in short]):.4f}")
        print(f"  at/above median    (n={len(long_)}): mean coverage {st.mean([r[2] for r in long_]):.4f}")

        # the target shape: short AND dropping facts
        thr = st.median(lens) / 3
        under = [r for r in rows if r[1] < thr and r[2] < 0.999]
        print(f"\n  UNDER-GENERATED (len < {int(thr)} chars AND coverage < 1.0): {len(under)}")
        for cid, L, c, nf, ag in sorted(under, key=lambda r: r[1]):
            print(f"    {cid}  len={L:5}  coverage={c:.3f}  facts={nf}  judge_agree={ag}")
        print()


if __name__ == "__main__":
    main()
