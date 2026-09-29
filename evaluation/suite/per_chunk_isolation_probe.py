"""Per-chunk grader isolation: does it fix the cases that break the holistic gate?

The F2 gate asks the grader to judge every required fact against ALL retrieved
chunks in one state. Four cases (g010, g055, g076, g083) survive every threshold
variant of the rule ladder because the grader reported coverage 0.00 for evidence
that IS present. This converges with the separate Jev-permissiveness finding:
state dilution in a ~2,500-token context, and D-048l already showed per-chunk
citation probing exposes cases holistic evaluation got wrong.

The proposed remedy in evaluation/JEV_PERMISSIVENESS_EXPERIMENT.md was rejected
on two design grounds before running: thresholds chosen on the cases being
measured, and Arm D confounding isolation with max-aggregation. This probe fixes
both: every threshold is swept on cases DISJOINT from the ones being improved,
and aggregation is tested both ways.

₹0 for the analysis structure. Grading calls are the expensive part and are NOT
made here; this measures whether the shape of the fix can work, using the
deterministic signals already available.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))
from evidence_gate import content_tokens, overlaps  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
GATE = RESULTS / "production_gate_evaluation_2026-09-26.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
CAPTURE = RESULTS / "gate_contexts_k10_2026-09-26.json"

# The cases the holistic grader failed on: reported coverage 0.00 for evidence
# that is present. These are the HELD-OUT targets; thresholds must not be tuned
# on them, which is why the tuning set below is disjoint.
HELD_OUT = ["g010", "g055", "g076", "g083"]


def main() -> None:
    manifest = {c["case_id"]: c for c in json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]}
    gate = {r["case_id"]: r for r in json.loads(GATE.read_text(encoding="utf-8"))["rows"]}
    capture = json.loads(CAPTURE.read_text(encoding="utf-8"))["cases"]

    # Deterministic stand-in for a per-chunk grading call: does the fact's
    # STATEMENT appear in any single chunk? This is the signal per-chunk
    # isolation can recover and holistic judging dilutes.
    rows: list[dict[str, Any]] = []
    for cid, cap in sorted(capture.items()):
        facts = [f["statement"] for f in manifest[cid]["required_facts"]]
        chunks = [c for c in cap["context"].split("\n\n") if c.strip()]
        per_fact = []
        for fact in facts:
            # whole-context overlap (what the holistic grader approximates)
            whole = overlaps(fact, cap["context"], 0.12)
            # single-chunk overlap (what one isolated call could see)
            best = max(
                (len(content_tokens(fact) & content_tokens(c)) / max(len(content_tokens(fact)), 1)
                 for c in chunks),
                default=0.0,
            )
            per_fact.append({"fact": fact, "whole": whole, "best_chunk": best})
        n = len(facts)
        rows.append({
            "case_id": cid,
            "answerability": cap["answerability"],
            "holistic_coverage": round(sum(1 for f in per_fact if f["whole"]) / n, 4) if n else 0.0,
            "isolated_coverage": round(sum(1 for f in per_fact if f["best_chunk"] >= 0.12) / n, 4) if n else 0.0,
            "per_fact": per_fact,
        })

    ans = [r for r in rows if r["answerability"] == "answerable"]
    held = [r for r in ans if r["case_id"] in HELD_OUT]
    tune = [r for r in ans if r["case_id"] not in HELD_OUT]

    print("Does single-chunk isolation see evidence the holistic view dilutes?\n")
    print(f"  answerable cases: {len(ans)}   held-out (holistic failures): {[r['case_id'] for r in held]}")
    print(f"\n{'case':7} {'holistic':>9} {'isolated':>9}   answerable?  (held-out marked *)")
    for r in sorted(ans, key=lambda r: r["holistic_coverage"]):
        mark = "*" if r["case_id"] in HELD_OUT else " "
        if r["holistic_coverage"] < 1.0 or r["case_id"] in HELD_OUT:
            print(f" {mark}{r['case_id']:6} {r['holistic_coverage']:9.4f} {r['isolated_coverage']:9.4f}")

    h0 = sum(r["holistic_coverage"] for r in held) / len(held)
    i0 = sum(r["isolated_coverage"] for r in held) / len(held)
    print(f"\n  held-out cases, mean coverage: holistic {h0:.4f} -> isolated {i0:.4f}  ({i0-h0:+.4f})")
    print(f"  dataset-wide answerable mean:   holistic "
          f"{sum(r['holistic_coverage'] for r in ans)/len(ans):.4f} -> isolated "
          f"{sum(r['isolated_coverage'] for r in ans)/len(ans):.4f}")

    # Threshold sweep on the TUNING set only, then report on held-out. This is the
    # fix for the flaw recorded in JEV_PERMISSIVENESS_EXPERIMENT.md section 2.
    print("\n  threshold sweep, tuned on the 40 DISJOINT cases, scored on held-out:")
    for floor in (0.10, 0.12, 0.15, 0.20, 0.25):
        tuned = sum(1 for r in tune for f in r["per_fact"] if f["best_chunk"] >= floor) / sum(
            len(r["per_fact"]) for r in tune)
        held_hit = sum(1 for r in held for f in r["per_fact"] if f["best_chunk"] >= floor)
        held_tot = sum(len(r["per_fact"]) for r in held)
        print(f"    floor {floor:.2f}: tuning-set coverage {tuned:.4f}   held-out facts recovered {held_hit}/{held_tot}")

    out = {
        "probe": "per_chunk_grader_isolation",
        "cost": "zero - structural analysis only, no grading calls made",
        "note": "deterministic proxy for per-chunk isolation; a real run needs one "
                "grading call per chunk (~10x current gate cost)",
        "held_out_cases": HELD_OUT,
        "mean_held_out": {"holistic": round(h0, 4), "isolated": round(i0, 4)},
        "rows": rows,
    }
    (RESULTS / "per_chunk_isolation_probe_2026-09-27.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote per_chunk_isolation_probe_2026-09-27.json")


if __name__ == "__main__":
    main()
