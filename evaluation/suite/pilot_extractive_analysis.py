"""Apply the pre-registered analysis in EXTRACTIVE_PREREG_2026-10-07.md.

Rules, fixed before the clean run:
  - an arm-result is invalid if finish_reason == 'length' or the answer is empty
  - a case enters the primary analysis only if BOTH arms are valid
  - primary: mean paired delta (overlap - rank) in macro fact coverage
  - 20,000-resample paired bootstrap, seed 0, percentile 95% CI
  - decision: adopt overlap only if the CI lower bound > 0
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GEN = ROOT / "evaluation" / "results" / "pilot_extractive_nim_nemotron-3-super-120b-a12b_n44.json"
JUDGE = ROOT / "evaluation" / "results" / "atomic_pilot_extractive_n44_judge_input.json"
N_BOOT, SEED = 20000, 0


def boot(deltas):
    rng = random.Random(SEED)
    s = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(N_BOOT))
    return s[int(0.025 * len(s))], s[int(0.975 * len(s))], sum(1 for x in s if x > 0) / len(s)


def report(name, pairs):
    if not pairs:
        print(f"  {name}: no pairs")
        return
    d = [b - a for _, a, b in pairs]
    mean = sum(d) / len(d)
    lo, hi, p = boot(d)
    verdict = "ADOPT overlap" if lo > 0 else "NEGATIVE - keep rank truncation"
    print(f"  {name}: n={len(d)} delta={mean:+.4f} CI95=[{lo:+.4f}, {hi:+.4f}] "
          f"P(>0)={p:.3f}  -> {verdict}")


def main() -> None:
    gen = json.loads(GEN.read_text(encoding="utf-8"))
    judge = json.loads(JUDGE.read_text(encoding="utf-8"))

    finish = {}
    for row in gen["rows"]:
        for arm, res in row["arms"].items():
            invalid = res["finish_reason"] == "length" or not res["answer"].strip()
            finish[(row["case_id"], arm)] = invalid

    cov = {}
    for r in judge["rows"]:
        cov[(r["case_id"], r["arm"])] = r["fact_coverage"]

    all_pairs, valid_pairs, dropped = [], [], []
    for cid in sorted({c for c, _ in cov}):
        a, b = cov.get((cid, "rank")), cov.get((cid, "overlap"))
        if a is None or b is None:
            continue
        all_pairs.append((cid, a, b))
        if finish.get((cid, "rank")) or finish.get((cid, "overlap")):
            dropped.append(cid)
        else:
            valid_pairs.append((cid, a, b))

    print("PRIMARY ANALYSIS (exclusion rule applied)")
    report("valid pairs", valid_pairs)
    if dropped:
        print(f"  cases dropped (an arm hit finish_reason=length or empty answer): {', '.join(dropped)}")
    print()
    print("SECONDARY / SENSITIVITY (all 44 cases, no exclusions)")
    report("all pairs", all_pairs)
    print()

    print("Arm-level summary (all cases):")
    for arm in ("rank", "overlap"):
        s = judge["by_arm"][arm]
        print(f"  {arm:8} macro={s['fact_coverage_macro']:.4f} micro={s['fact_coverage_micro']:.4f} "
              f"full={s['full_coverage_rate']:.4f} unfaithful={s['unsupported_rate']:.4f} "
              f"contra={s['contradiction_rate']:.4f}")

    print()
    print("Cases that differ (valid pairs only):")
    for cid, a, b in valid_pairs:
        if a != b:
            print(f"  {cid}: rank={a:.3f} overlap={b:.3f} delta={b - a:+.3f}")


if __name__ == "__main__":
    main()
