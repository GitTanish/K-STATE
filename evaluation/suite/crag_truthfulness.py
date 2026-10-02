"""CRAG-style penalised truthfulness score.

Adopted from Meta's Comprehensive RAG Benchmark (arXiv 2406.04744), which scores
each answer perfect=1, acceptable=0.5, missing=0, incorrect=-1 and averages,
explicitly preferring a missing answer over a wrong one because hallucination is
more harmful.

Why this exists here: the locked `fact_coverage_macro` metric is coverage-only and
blind to the difference between "I don't know" and a confidently wrong answer. A
system that refuses everything and one that fabricates score identically on it.
This module supplies the missing axis, computed only from signals the atomic judge
already validates.

LABEL RULES - LOCKED BEFORE ANY RESULT WAS INSPECTED. Do not retune these after
seeing outputs; that is the mistake that produced the mis-ranked
`corrective_prioritized` arm and the overstated +0.087 context effect. Per-fact
state and per-case signals come from `atomic_fact_judge.py` run with
`--include-context`, so `unsupported_claim` is a real faithfulness judgement
against the retrieved context rather than gold-alignment.

  1. refused, or the gate produced no answer   -> missing    (0.0)
  2. a required fact is contradicted, OR the answer conflicts with the retrieved
     context                                          -> incorrect (-1.0)
  3. an unsupported specific claim AND fact_coverage < HALF  -> incorrect (-1.0)
     (predominantly fabricated content)
  4. every required fact supported and no unsupported claim -> perfect   (1.0)
  5. otherwise                                  -> acceptable (0.5)

An unsupported claim without a contradiction maps to `acceptable`, not
`incorrect`: extra unverified material is a flaw, but the answer still addresses
the question. Only rule 3, where the unsupported material dominates, escalates.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "evaluation" / "results"

SCORES = {"perfect": 1.0, "acceptable": 0.5, "missing": 0.0, "incorrect": -1.0}
HALF = 0.5
ARMS = [
    ("k=10 corrective (SHIPPED)", "atomic_final_production_eval_gpt4omini_2026-09-26.json", "corrective_prioritized"),
    # FROZEN PRODUCTION BASELINE - the number retrieval experiments must beat.
    # Real compiled graph, unmodified routing, gpt-4o-mini, no-refine + enumerate.
    # Evaluated 2026-09-27. See EVALUATION.md section 0.2.
    ("PRODUCTION BASELINE (end-to-end)", "_ctx_prod/atomic_production_graph_4omini_2026-09-27.json", "production_graph"),
    ("PRODUCTION + fact-preservation", "_ctx_preserve/atomic_production_graph_preserve_2026-09-27.json", "production_graph"),
    ("PRODUCTION + slim enumeration (A)", "_ctx_slim/atomic_production_graph_slim_2026-09-27.json", "production_graph"),
    ("PRODUCTION + evidence-bound (B)", "_ctx_eb/atomic_production_graph_evidencebound_2026-09-27.json", "production_graph"),
    ("k=20 corrective", "_ctx_mode/atomic_ctx20_corrective_full_2026-09-26.json", "corrective_prioritized"),
    ("k=30 corrective", "_ctx_mode/atomic_ctx30_corrective_full_2026-09-26.json", "corrective_prioritized"),
    ("k=20 no-refine", "_ctx_mode/atomic_gen_norefine_k20_2026-09-26.json", "corrective_prioritized_norefine"),
    ("k=20 enumerate", "_ctx_mode/atomic_gen_enumerate_k20_2026-09-26.json", "corrective_prioritized_enumerate"),
    ("k=20 no-refine+enumerate", "_ctx_mode/atomic_gen_norefine_enumerate_k20_2026-09-26.json", "corrective_prioritized_norefine_enumerate"),
    ("k=10 no-refine (NEW)", "_ctx_k10/atomic_k10_norefine_2026-09-26.json", "corrective_prioritized_norefine"),
    ("k=10 no-refine+enumerate (NEW)", "_ctx_k10/atomic_k10_norefine_2026-09-26.json", "corrective_prioritized_norefine_enumerate"),
]
# The benchmark artifacts the judged rows came from, for refusal detection.
BENCHMARKS = {
    "atomic_final_production_eval_gpt4omini_2026-09-26.json": "final_production_eval_gpt4omini_2026-09-26.json",
    "_ctx_prod/atomic_production_graph_4omini_2026-09-27.json": "production_graph_4omini_2026-09-27.json",
    "_ctx_preserve/atomic_production_graph_preserve_2026-09-27.json": "production_graph_preserve_2026-09-27.json",
    "_ctx_slim/atomic_production_graph_slim_2026-09-27.json": "production_graph_slim_2026-09-27.json",
    "_ctx_eb/atomic_production_graph_evidencebound_2026-09-27.json": "production_graph_evidencebound_2026-09-27.json",
    "_ctx_mode/atomic_ctx20_corrective_full_2026-09-26.json": "ctx20_corrective_full_2026-09-26.json",
    "_ctx_mode/atomic_ctx30_corrective_full_2026-09-26.json": "ctx30_corrective_full_2026-09-26.json",
    "_ctx_mode/atomic_gen_norefine_k20_2026-09-26.json": "gen_norefine_k20_2026-09-26.json",
    "_ctx_mode/atomic_gen_enumerate_k20_2026-09-26.json": "gen_enumerate_k20_2026-09-26.json",
    "_ctx_mode/atomic_gen_norefine_enumerate_k20_2026-09-26.json": "gen_norefine_enumerate_k20_2026-09-26.json",
    "_ctx_k10/atomic_k10_norefine_2026-09-26.json": "k10_norefine_2026-09-26.json",
}


def label_case(row: dict[str, Any], refused: bool) -> tuple[str, str]:
    """Return (label, reason) for one judged case-arm row."""
    if refused:
        return "missing", "gate refused or produced no answer"
    if row.get("any_contradiction"):
        return "incorrect", "a required fact was contradicted"
    if row.get("contradicts_context") == "yes":
        return "incorrect", "answer conflicts with the retrieved context"
    coverage = row.get("fact_coverage") or 0.0
    if row.get("unsupported_claim") == "yes" and coverage < HALF:
        return "incorrect", f"unsupported claim dominates (coverage {coverage:.2f} < {HALF})"
    if coverage >= 1.0 and row.get("unsupported_claim") != "yes":
        return "perfect", "all required facts supported, nothing unsupported"
    return "acceptable", f"partial coverage {coverage:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(RESULTS / "crag_truthfulness_2026-09-26.json"))
    args = parser.parse_args()

    out: dict[str, Any] = {
        "score": "CRAG-style penalised truthfulness (arXiv 2406.04744 section 4)",
        "scale": SCORES,
        "rules_locked": True,
        "cost": "derived from existing judged artifacts; no new API calls",
        "arms": {},
    }

    print("CRAG-STYLE PENALISED TRUTHFULNESS")
    print("perfect=1  acceptable=0.5  missing=0  incorrect=-1   (rules locked in advance)\n")
    print(f"{'arm':28} {'truthful50':>10} {'ans_only':>9} {'perfect':>7} {'accept':>7} {'missing':>8} {'incorr':>7}")

    shipped = None
    for label, judged_rel, arm in ARMS:
        judged = json.loads((RESULTS / judged_rel).read_text(encoding="utf-8"))
        bench = json.loads((RESULTS / BENCHMARKS[judged_rel]).read_text(encoding="utf-8"))
        refused_ids = set()
        for case in bench["cases"]:
            entry = (case.get("answers") or {}).get(arm) or {}
            if entry.get("gate_blocked") or entry.get("refused") or not (entry.get("answer") or "").strip():
                refused_ids.add(case["case_id"])

        rows = [r for r in judged["rows"] if r["arm"] == arm]
        labels: list[str] = []
        per_case = []
        for row in rows:
            lab, reason = label_case(row, row["case_id"] in refused_ids)
            labels.append(lab)
            per_case.append({"case_id": row["case_id"], "label": lab, "score": SCORES[lab], "reason": reason})
        for case_id in sorted(refused_ids):
            if case_id not in {r["case_id"] for r in rows}:
                labels.append("missing")
                per_case.append({"case_id": case_id, "label": "missing", "score": 0.0, "reason": "gate refused"})

        counts = Counter(labels)
        truthfulness = sum(SCORES[l] for l in labels) / len(labels)
        # Answerable-only score: the end-to-end production run has NO refusals, so
        # its 50-case truthfulness is not comparable to the harness arms, which all
        # include 6 refusals scored 0.0. This column restricts every arm to the
        # answerable cases, which IS comparable. Read the two columns correctly:
        #   truthfulness_50   production is flattered (it abstains on nothing)
        #   answerable_only   apples to apples
        answerable_labels = [l for l in labels if l != "missing"]
        answerable_only = (
            sum(SCORES[l] for l in answerable_labels) / len(answerable_labels)
            if answerable_labels else None
        )
        if shipped is None:
            shipped = truthfulness
        out["arms"][label] = {
            "n": len(labels),
            "truthfulness": round(truthfulness, 4),
            # Must be persisted, not just printed. EVALUATION.md 0.2 and
            # APPROACHES_REPORT section 4 both quote answerable_only values; a
            # column that only reaches stdout is not reproducible from the
            # artifact, which is how it went missing in the first place.
            "answerable_only": (
                round(answerable_only, 4) if answerable_only is not None else None
            ),
            "n_answerable_labelled": len(answerable_labels),
            "counts": {k: counts.get(k, 0) for k in ("perfect", "acceptable", "missing", "incorrect")},
            "rates": {k: round(counts.get(k, 0) / len(labels), 4) for k in ("perfect", "acceptable", "missing", "incorrect")},
            "per_case": sorted(per_case, key=lambda x: x["case_id"]),
        }
        c = counts
        print(f"{label:28} {truthfulness:10.4f} {answerable_only:9.4f} {c.get('perfect',0):7} {c.get('acceptable',0):7} "
              f"{c.get('missing',0):8} {c.get('incorrect',0):7}  {truthfulness - shipped:+.4f}")

    # Reference points: what do degenerate policies score?
    n_ans, n_unans = 44, 6
    out["reference_policies"] = {
        "answer_everything_perfect_on_answerable": round(n_ans / (n_ans + n_unans), 4),
        "answer_everything_wrong_on_answerable": round(-n_ans / (n_ans + n_unans), 4),
        "refuse_everything": round(0.0 * n_ans / (n_ans + n_unans) + 1.0 * n_unans / (n_ans + n_unans), 4),
    }
    print("\nDegenerate-policy reference points (why a single scalar is needed):")
    for k, v in out["reference_policies"].items():
        print(f"  {k:46} {v:+.4f}")

    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {Path(args.output).name}")


if __name__ == "__main__":
    main()
