"""Analyze eval_each_doc scores for improvement opportunities.

Checks:
1. Score distribution (are thresholds well-placed?)
2. Certainty calibration (is the 0.55 floor right?)
3. Routing accuracy (where does it fail?)
4. Blended formula (is 0.65/0.35 optimal?)

Run: .venv/Scripts/python.exe evaluation/suite/analyze_eval_scores.py
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT)
import sys
sys.path.insert(0, sys_path)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"


def main() -> None:
    gen = json.load(open(RESULTS / "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", encoding="utf-8"))
    ARM = "corrective_prioritized_norefine_enumerate"
    jud = json.load(open(RESULTS / "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", encoding="utf-8"))

    truth = {r["case_id"]: r for r in jud["rows"] if r["arm"] == ARM}

    rows = []
    for c in gen["cases"]:
        if c.get("answerability") != "answerable":
            continue
        a = (c.get("answers") or {}).get(ARM) or {}
        t = truth.get(c["case_id"], {})
        rows.append({
            "case_id": c["case_id"],
            "verdict": a.get("gate_decision"),
            "retrieval_confidence": a.get("retrieval_confidence", 0),
            "grader_certainty": a.get("grader_certainty", 0),
            "doc_scores": a.get("doc_scores", []),
            "coverage": t.get("fact_coverage", 0),
            "category": c.get("category", ""),
        })

    print("=" * 78)
    print("EVAL_EACH_DOC SCORE ANALYSIS (44 answerable cases)")
    print("=" * 78)

    # Score distribution
    rc = [r["retrieval_confidence"] for r in rows]
    print(f"\n  retrieval_confidence: min={min(rc):.3f} p25={sorted(rc)[11]:.3f} "
          f"median={st.median(rc):.3f} p75={sorted(rc)[33]:.3f} max={max(rc):.3f}")

    # Verdict distribution
    from collections import Counter
    verdicts = Counter(r["verdict"] for r in rows)
    print(f"  verdicts: {dict(verdicts)}")

    # Score vs coverage
    print(f"\n  coverage by verdict:")
    for v in ("GENERATE", "RETRY_LOCAL"):
        group = [r for r in rows if r["verdict"] == v]
        if group:
            covs = [r["coverage"] for r in group]
            print(f"    {v:12} n={len(group):2}  coverage mean={st.mean(covs):.3f}  "
                  f"min={min(covs):.3f}  max={max(covs):.3f}")

    # Certainty distribution
    gc = [r["grader_certainty"] for r in rows]
    print(f"\n  grader_certainty: min={min(gc):.3f} median={st.median(gc):.3f} max={max(gc):.3f}")

    # Cases near thresholds (potential misrouting)
    print(f"\n  cases near thresholds (0.2 < rc < 0.8):")
    for r in sorted(rows, key=lambda x: x["retrieval_confidence"]):
        if 0.2 < r["retrieval_confidence"] < 0.8:
            print(f"    {r['case_id']}  rc={r['retrieval_confidence']:.3f}  "
                  f"verdict={r['verdict']}  coverage={r['coverage']:.3f}  "
                  f"certainty={r['grader_certainty']:.2f}  [{r['category']}]")

    # Cases where verdict disagrees with coverage
    print(f"\n  cases where verdict and coverage disagree:")
    for r in rows:
        if r["verdict"] == "GENERATE" and r["coverage"] < 0.5:
            print(f"    {r['case_id']}  GENERATE but coverage={r['coverage']:.3f}  [{r['category']}]")
        if r["verdict"] == "RETRY_LOCAL" and r["coverage"] == 1.0:
            print(f"    {r['case_id']}  RETRY_LOCAL but coverage={r['coverage']:.3f}  [{r['category']}]")

    # Doc score distribution
    all_scores = []
    for r in rows:
        all_scores.extend(r["doc_scores"])
    if all_scores:
        print(f"\n  doc_scores: n={len(all_scores)}  mean={st.mean(all_scores):.3f}  "
              f"median={st.median(all_scores):.3f}")
        bands = Counter()
        for s in all_scores:
            if s >= 0.85: bands["DIRECT"] += 1
            elif s >= 0.45: bands["PARTIAL"] += 1
            elif s >= 0.15: bands["TANGENTIAL"] += 1
            else: bands["IRRELEVANT"] += 1
        print(f"  bands: {dict(bands)}")

    # Improvement opportunities
    print()
    print("=" * 78)
    print("IMPROVEMENT OPPORTUNITIES")
    print("=" * 78)

    # 1. Threshold tuning
    gen_cov = [r["coverage"] for r in rows if r["verdict"] == "GENERATE"]
    retry_cov = [r["coverage"] for r in rows if r["verdict"] == "RETRY_LOCAL"]
    if gen_cov and retry_cov:
        print(f"\n  1. THRESHOLD TUNING")
        print(f"     GENERATE:     coverage {min(gen_cov):.3f}–{max(gen_cov):.3f} (mean {st.mean(gen_cov):.3f})")
        print(f"     RETRY_LOCAL: coverage {min(retry_cov):.3f}–{max(retry_cov):.3f} (mean {st.mean(retry_cov):.3f})")
        overlap = [r for r in rows if r["verdict"] == "RETRY_LOCAL" and r["coverage"] > 0.8]
        print(f"     RETRY_LOCAL with coverage > 0.8: {len(overlap)} (could be GENERATE)")
        missed = [r for r in rows if r["verdict"] == "GENERATE" and r["coverage"] < 0.5]
        print(f"     GENERATE with coverage < 0.5: {len(missed)} (could be RETRY_LOCAL)")

    # 2. Certainty calibration
    print(f"\n  2. CERTAINTY CALIBRATION")
    high_cert = [r for r in rows if r["grader_certainty"] >= 0.8]
    low_cert = [r for r in rows if r["grader_certainty"] < 0.5]
    print(f"     high certainty (≥0.8): {len(high_cert)} cases")
    print(f"     low certainty (<0.5): {len(low_cert)} cases")
    for r in low_cert:
        print(f"       {r['case_id']}  cert={r['grader_certainty']:.2f}  rc={r['retrieval_confidence']:.3f}  "
              f"verdict={r['verdict']}  coverage={r['coverage']:.3f}")

    # 3. Blended formula
    print(f"\n  3. BLENDED FORMULA (0.65·max + 0.35·top3)")
    max_scores = [max(r["doc_scores"]) if r["doc_scores"] else 0 for r in rows]
    blended = [r["retrieval_confidence"] for r in rows]
    # How often does max differ from blended significantly?
    diffs = [abs(m - b) for m, b in zip(max_scores, blended)]
    print(f"     mean |max - blended| = {st.mean(diffs):.3f}")
    print(f"     max |max - blended| = {max(diffs):.3f}")
    # Cases where max > 0.7 but blended < 0.7 (blocked by formula)
    blocked = [r for r in rows if max(r["doc_scores"] or [0]) > 0.7 and r["retrieval_confidence"] < 0.7]
    print(f"     cases with max>0.7 but blended<0.7: {len(blocked)} (formula blocks CORRECT)")

    out = RESULTS / "eval_score_analysis_2026-10-07.json"
    out.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
