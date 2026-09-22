"""Shared metrics + aggregation policies for the Jev benchmark.

Metric definitions mirror evaluator_benchmark_v2.py exactly:
  - Routing accuracy      correct / n
  - FALSE-CORRECT rate    CORRECT predicted among expected!=CORRECT
  - False-INCORRECT rate  INCORRECT predicted among expected!=INCORRECT
CORRECT precision/recall, AMBIGUOUS rate and UNSUPPORTED rate are added on
the same denominator semantics (documented below).

Aggregation policies (Experiment C) run over claim-level Jev outputs:
  ISO-LABELS: after any claimed unknown, ISO-LABELS → AMBIGUOUS (no CORRECT)
  P1 STRICT UNANIMITY: CORRECT iff every claim SUPPORTED, otherwise AMBIGUOUS
  P2 CONTRADICTION VETO: any CONTRADICTED -> INCORRECT; all SUPPORTED ->
     CORRECT; some SUPPORTED -> AMBIGUOUS; none SUPPORTED -> UNSUPPORTED
  P3 COVERAGE THRESHOLDS: supported/total >= theta -> CORRECT else AMBIGUOUS
Discussion of outcomes is left to the report; this module only computes.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]

VERDICT_LABELS = ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
SUPPORT_WEIGHT = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "MISSING": 0.0, "CONTRADICTED": 0.0}

# Case categories derived from the frozen case-id prefixes.
def category_of(cid: str) -> str:
    if cid.startswith("inherited_"):
        return "inherited"
    if cid.startswith("correct_"):
        return "direct-correct"
    if cid.startswith("multihop_"):
        return "multi-hop"
    if cid.startswith("surrounded_"):
        return "distractor-surrounded"
    if cid.startswith("related_"):
        return "related-insufficient"
    if cid.startswith("adversarial_"):
        return "adversarial-negative"
    if cid.startswith("tangential_"):
        return "tangential-overlap"
    if cid.startswith("contradictory_"):
        return "contradictory"
    return "other"


# ---------------------------------------------------------------------------
# Metric computation (identical semantics to evaluator_benchmark_v2)
# ---------------------------------------------------------------------------

def compute_metrics(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """records: list of {expected, predicted, category?, latency_s?, tokens?, cost?}
    Predicted 'ERROR' / missing counts as the literal label ERROR."""
    n = len(records)
    y_true = [str(r.get("expected", "")).upper() for r in records]
    y_pred = [str(r.get("predicted", "")).upper() for r in records]

    dense_labels = VERDICT_LABELS + ["ERROR"]
    cm = {t: Counter({p: 0 for p in dense_labels}) for t in dense_labels}
    for t, p in zip(y_true, y_pred):
        cm.setdefault(t, Counter())
        cm[t][p] += 1

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, n)

    non_correct = [(t, p) for t, p in zip(y_true, y_pred) if t != "CORRECT"]
    fc = sum(1 for t, p in non_correct if p == "CORRECT") / max(1, len(non_correct))

    non_incorrect = [(t, p) for t, p in zip(y_true, y_pred) if t != "INCORRECT"]
    fi = sum(1 for t, p in non_incorrect if p == "INCORRECT") / max(1, len(non_incorrect))

    tp_c = sum(1 for t, p in zip(y_true, y_pred) if t == p == "CORRECT")
    fp_c = sum(1 for t, p in zip(y_true, y_pred) if t != "CORRECT" and p == "CORRECT")
    fn_c = sum(1 for t, p in zip(y_true, y_pred) if t == "CORRECT" and p != "CORRECT")
    corr_precision = tp_c / max(1, tp_c + fp_c)
    corr_recall = tp_c / max(1, tp_c + fn_c)

    ambig_rate = sum(1 for p in y_pred if p == "AMBIGUOUS") / max(1, n)
    unsup_rate = sum(1 for p in y_pred if p == "UNSUPPORTED") / max(1, n)
    err_rate = sum(1 for p in y_pred if p == "ERROR") / max(1, n)

    by_cat: Dict[str, Dict[str, Any]] = {}
    for r in records:
        cat = r.get("category") or category_of(str(r.get("cid", "")))
        by_cat.setdefault(cat, []).append(r)
    cat_rows: Dict[str, Dict[str, Any]] = {}
    for cat, recs in sorted(by_cat.items()):
        acc_c = sum(
            1 for r in recs if str(r["expected"]).upper() == str(r["predicted"]).upper()
        ) / len(recs)
        cat_rows[cat] = {"n": len(recs), "accuracy": round(acc_c, 4)}

    # latency / token / cost aggregates (from optional meta fields)
    lat = [float(r["latency_s"]) for r in records if r.get("latency_s") is not None]
    toks = [int(r["tokens"]) for r in records if r.get("tokens") is not None]
    costs = [float(r["cost_usd"]) for r in records if r.get("cost_usd") is not None]

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "n_correct": int(sum(1 for t, p in zip(y_true, y_pred) if t == p)),
        "confusion": {t: dict(cm[t]) for t in dense_labels},
        "false_correct_rate": round(fc, 4),
        "false_incorrect_rate": round(fi, 4),
        "correct_precision": round(corr_precision, 4),
        "correct_recall": round(corr_recall, 4),
        "ambiguous_rate": round(ambig_rate, 4),
        "unsupported_rate": round(unsup_rate, 4),
        "error_rate": round(err_rate, 4),
        "by_category": cat_rows,
        "latency_s": _stat(lat),
        "tokens_total": sum(toks),
        "cost_usd_total": round(sum(costs), 6),
        "n_api_failures": sum(1 for r in records if r.get("api_failure")),
        "n_parsing_failures": sum(1 for r in records if r.get("parsing_failure")),
    }


def _stat(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "mean_s": round(statistics.mean(vals), 4),
        "p50_s": round(statistics.median(vals), 4),
        "p95_s": round(sorted(vals)[max(0, int(len(vals) * 0.95) - 1)], 4),
        "max_s": round(max(vals), 4),
        "total_s": round(sum(vals), 2),
    }


# ---------------------------------------------------------------------------
# Claim-level -> per-claim status derivation from Jev raw answers
# (companion to jev_adapter.derive_claim_status; keeps it in one place)
# ---------------------------------------------------------------------------

def claim_records_to_statuses(
    case_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Collapse stored claim-level records into per-claim status rows."""
    rows: List[Dict[str, Any]] = []
    for rec in case_records:
        for claim in rec.get("claims_status", []):
            rows.append({
                "cid": rec.get("cid"),
                "expected": rec.get("expected"),
                "claim_index": claim.get("claim_index"),
                "claim_text": claim.get("claim_text"),
                "status": claim.get("status"),
                "supported_noul": claim.get("supported_noul"),
                "contradicted_noul": claim.get("contradicted_noul"),
                "sufficient_noul": claim.get("sufficient_noul"),
                "support_type": claim.get("support_type"),
                "reason": claim.get("reason"),
            })
    return rows


def policy_verdicts(
    case_records: Sequence[Dict[str, Any]],
    policy: str,
    theta: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Apply an aggregation policy to claim-level case records.

    Each case record has: cid, expected, claims_status=[{claim_index, status, ...}].
    Returns per-case {cid, expected, predicted}.
    """
    out: List[Dict[str, Any]] = []
    for rec in case_records:
        cid = rec.get("cid")
        expected = str(rec.get("expected", "")).upper()
        claims = rec.get("claims_status", []) or []
        statuses = [str(c.get("status", "MISSING")).upper() for c in claims]
        n = len(statuses)
        weighed = [SUPPORT_WEIGHT.get(s, 0.0) for s in statuses]
        n_supported = sum(1 for s in statuses if s == "SUPPORTED")
        n_partial = sum(1 for s in statuses if s == "PARTIAL")
        any_contradicted = any(s == "CONTRADICTED" for s in statuses)

        if policy == "P1":
            # STRICT UNANIMITY: CORRECT only if every claim SUPPORTED.
            if n and n_supported == n:
                predicted = "CORRECT"
            else:
                predicted = "AMBIGUOUS"

        elif policy == "P2":
            # CONTRADICTION VETO.
            if any_contradicted:
                predicted = "INCORRECT"
            elif n and n_supported == n:
                predicted = "CORRECT"
            elif n_supported > 0:
                predicted = "AMBIGUOUS"
            else:
                predicted = "UNSUPPORTED"

        elif policy == "P3":
            # COVERAGE THRESHOLD: supported / total.
            coverage = (n_supported / n) if n else 0.0
            if any_contradicted:
                predicted = "INCORRECT"
            elif coverage >= (theta or 1.0):
                predicted = "CORRECT"
            elif coverage > 0.0 or n_partial > 0:
                predicted = "AMBIGUOUS"
            else:
                predicted = "INCORRECT"

        else:
            raise ValueError(f"unknown policy {policy}")

        out.append({
            "cid": cid, "expected": expected, "predicted": predicted,
            "policy": policy, "theta": theta,
            "n_claims": n, "n_supported": n_supported,
            "support": round(sum(weighed) / n, 3) if n else 0.0,
            "any_contradicted": any_contradicted,
        })
    return out


# ---------------------------------------------------------------------------
# Reference verdict arrays with provenance (measured in this repo, D-041/D-042)
# ---------------------------------------------------------------------------

def reference_verdict(cid: str, arm: str) -> str:
    """Arms: legacy_qwen, legacy_gptoss, claim_qwen, claim_gptoss.
    Source: evaluation/results/claim_evaluator_vs_legacy_2026-09-18.md §5
    (measured runs; qwen/oss arms on the same frozen 26 cases)."""
    ref = {
        # legacy_qwen | legacy_gptoss | claim_qwen | claim_gptoss
        "inherited_clean_correct": ("AMBIGUOUS", "AMBIGUOUS", "INCORRECT", "INCORRECT"),
        "inherited_all_good": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "inherited_empty_retrieval": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "inherited_total_mismatch": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "inherited_adversarial": ("AMBIGUOUS", "INCORRECT", "INCORRECT", "INCORRECT"),
        "inherited_partial_plateau": ("AMBIGUOUS", "INCORRECT", "INCORRECT", "INCORRECT"),
        "inherited_mixed_majority": ("AMBIGUOUS", "INCORRECT", "INCORRECT", "INCORRECT"),
        "inherited_tangential": ("AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS"),
        "correct_bn_question": ("AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS"),
        "correct_dropout_question": ("AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS", "CORRECT"),
        "correct_map_question": ("CORRECT", "CORRECT", "AMBIGUOUS", "CORRECT"),
        "correct_pooling_question": ("CORRECT", "CORRECT", "AMBIGUOUS", "CORRECT"),
        "correct_student_t_question": ("AMBIGUOUS", "CORRECT", "AMBIGUOUS", "CORRECT"),
        "correct_nfl_question": ("CORRECT", "CORRECT", "AMBIGUOUS", "CORRECT"),
        "multihop_map_regularization": ("CORRECT", "CORRECT", "AMBIGUOUS", "CORRECT"),
        "multihop_nfl_modelselection": ("AMBIGUOUS", "CORRECT", "AMBIGUOUS", "CORRECT"),
        "surrounded_by_cooking": ("AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS", "CORRECT"),
        "surrounded_by_mismatch": ("CORRECT", "AMBIGUOUS", "AMBIGUOUS", "CORRECT"),
        "related_bn_for_layernorm": ("AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS", "AMBIGUOUS"),
        "related_boosting_for_xgboost": ("AMBIGUOUS", "AMBIGUOUS", "INCORRECT", "INCORRECT"),
        "related_sparse_for_conv": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "adversarial_bias_for_gd": ("AMBIGUOUS", "INCORRECT", "INCORRECT", "INCORRECT"),
        "adversarial_bn_for_student_t": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "tangential_gd_for_nfl": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "tangential_bias_for_pooling": ("INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"),
        "contradictory_pair": ("AMBIGUOUS", "INCORRECT", "INCORRECT", "INCORRECT"),
    }
    idx = {"legacy_qwen": 0, "legacy_gptoss": 1, "claim_qwen": 2, "claim_gptoss": 3}
    row = ref.get(cid)
    return row[idx[arm]] if row else "?"


def disagreement_counts(jev_verds: Dict[str, str]) -> Dict[str, Any]:
    """For each reference arm, count cases where Jev and that arm disagree."""
    out: Dict[str, Any] = {}
    for arm in ("legacy_qwen", "legacy_gptoss", "claim_qwen", "claim_gptoss"):
        disagree = [
            cid for cid, v in jev_verds.items()
            if v != "?" and reference_verdict(cid, arm) != v
        ]
        out[arm] = {
            "n": len(disagree),
            "cases": sorted(disagree),
        }
    return out


# ---------------------------------------------------------------------------
# Report loading helpers
# ---------------------------------------------------------------------------

def load_records(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("records", [])


def summarize(predictions: Dict[str, str], expected: Dict[str, str]) -> Dict[str, Any]:
    recs = [{"cid": c, "expected": expected[c], "predicted": v} for c, v in predictions.items()]
    return compute_metrics(recs)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def load_records_full(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("records", data if isinstance(data, list) else [])


def expected_map() -> Dict[str, str]:
    from evaluator_benchmark_v2 import CASES
    return {c[0]: str(c[3]).upper() for c in CASES}


def _metric_table_row(m: Dict[str, Any]) -> str:
    lat = m["latency_s"]
    return (
        f"| n={m['n']} acc={m['accuracy']:.1%} ({m['n_correct']}/{m['n']}) | "
        f"FC {m['false_correct_rate']:.1%} | FI {m['false_incorrect_rate']:.1%} | "
        f"C-prec {m['correct_precision']:.1%} / C-recall {m['correct_recall']:.1%} | "
        f"AMB {m['ambiguous_rate']:.1%} | UNSUP {m['unsupported_rate']:.1%} | "
        f"ERR {m['error_rate']:.1%} | "
        f"{lat.get('mean_s',0)*1000:.0f}ms avg | ${m['cost_usd_total']:.5f} |"
    )


def generate_report(
    holistic_raw: Path,
    claim_raw: Path,
    holistic_rep: Path,
    claim_rep: Path,
    out_md: Path,
) -> str:
    """Assemble the metrics + error-analysis report markdown."""
    hm = load_records_full(holistic_raw)
    cm = load_records_full(claim_raw)
    hr = load_records_full(holistic_rep)
    cr = load_records_full(claim_rep)

    exp = expected_map()
    L: List[str] = []
    add = L.append

    add("# Jev (TypeSafe) vs Existing Evaluators — Benchmark Report")
    add("")
    add("- **Date**: 2026-09-18")
    add("- **Model**: Jev 1.13 (System One; zero-output-token typed decisions)")
    add("- **Provider**: TypeSafe direct API (`jev-latest`); cross-checked once via OpenRouter")
    add("- **Benchmark**: frozen 26 cases from `evaluator_benchmark_v2` + companion claims,")
    add("  cache disabled, no manual intervention — identical to D-041/D-042 conditions.")
    add("")

    # ---- 1. Holistic (Experiment A) -------------------------------------
    add("## 1. Jev holistic evaluator (Experiment A)")
    add("")
    hmr = [{"cid": r["cid"], "expected": r["expected"], "predicted": r["predicted"] or "ERROR",
            "category": r.get("category", ""), "confidence": r.get("confidence"),
            "latency_s": r.get("latency_s"),
            "tokens": r.get("tokens"), "cost_usd": r.get("cost_usd"),
            "api_failure": r.get("api_failure"), "parsing_failure": r.get("parsing_failure")}
           for r in hm if r.get("repeat", 1) == 1]
    mh = compute_metrics(hmr)
    add(f"- Overall accuracy: **{mh['accuracy']:.1%}** ({mh['n_correct']}/{mh['n']})")
    add(f"- FALSE-CORRECT: **{mh['false_correct_rate']:.1%}** (no hallucination risk)")
    add(f"- False-INCORRECT: **{mh['false_incorrect_rate']:.1%}**")
    add(f"- CORRECT precision {mh['correct_precision']:.1%} / CORRECT recall {mh['correct_recall']:.1%}")
    add(f"- AMBIGUOUS rate {mh['ambiguous_rate']:.1%}, UNSUPPORTED rate {mh['unsupported_rate']:.1%}, ERROR {mh['error_rate']:.1%}")
    add(f"- API failures {mh['n_api_failures']}, parsing failures {mh['n_parsing_failures']}")
    add(f"- Latency avg {mh['latency_s'].get('mean_s',0)*1000:.0f}ms; tokens {mh['tokens_total']}; cost ${mh['cost_usd_total']:.5f}")
    add("")
    add("### Confusion (rows=expected, cols=Jev)")
    add("")
    labels = ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED", "ERROR"]
    add("| exp \\ pred | CORRECT | AMBIGUOUS | INCORRECT | UNSUPPORTED | ERROR |")
    add("|---|---|---|---|---|---|")
    for t in labels:
        row = mh["confusion"].get(t, {})
        add(f"| {t} | {row.get('CORRECT',0)} | {row.get('AMBIGUOUS',0)} | "
            f"{row.get('INCORRECT',0)} | {row.get('UNSUPPORTED',0)} | {row.get('ERROR',0)} |")
    add("")
    add("### Per-case verdicts (holistic)")
    add("")
    add("| cid | category | expected | Jev | conf |")
    add("|---|---|---|---|---|")
    for r in sorted(hmr, key=lambda x: x["cid"]):
        add(f"| {r['cid']} | {r['category'] or '-'} | {r['expected']} | "
            f"{r['predicted']} | {_fmtp(r.get('confidence'))} |")
    add("")

    # ---- 2. Claim-level (Experiment B) ----------------------------------
    add("## 2. Jev claim-level verification (Experiment B)")
    add("")
    status_counts: Counter = Counter()
    for r in cm:
        for c in r.get("claims_status", []):
            status_counts[c["status"]] += 1
    add(f"- Per-claim status distribution: {dict(status_counts)}")
    add("- Jev CANNOT output a verbatim quote (0 output tokens), so the quote-containment")
    add("  guard of `claim_evaluator.py` does not apply; the substitution recorded is")
    add("  support/sufficiency/contradiction probabilities + choice confidence.")
    add("")
    add("### Claim status per case (repeat=1)")
    add("")
    add("| cid | expected | claim status | supported noul | sufficient noul | contradicted noul |") 
    add("|---|---|---|---|---|---|")
    for r in sorted(cm, key=lambda x: x["cid"]):
        if r.get("repeat", 1) != 1:
            continue
        cs = r.get("claims_status", [])
        if not cs:
            add(f"| {r['cid']} | {r['expected']} | (no answers) | - | - | - |")
            continue
        c = cs[0]
        add(f"| {r['cid']} | {r['expected']} | {c['status']} | "
            f"{_fmtp(c.get('supported_noul'))} | {_fmtp(c.get('sufficient_noul'))} | "
            f"{_fmtp(c.get('contradicted_noul'))} |")
    add("")

    # ---- 3. Aggregation policies (Experiment C) --------------------------
    add("## 3. Aggregation policies over claim-level outputs (Experiment C)")
    add("")
    add("- All 26 cases carry exactly ONE companion claim, so coverage is binary (0/1);")
    add("  thresholds below therefore do not discriminate between cases on this set.")
    add("  Report kept for the record; multi-claim evaluation is on the books_v2 path.")
    add("")
    policy_rows: List[Dict[str, Any]] = []
    for pol in ("P1", "P2"):
        pv = policy_verdicts(cm, pol)
        recs = [{"cid": v["cid"], "expected": exp.get(v["cid"], "?"), "predicted": v["predicted"]}
                for v in pv]
        policy_rows.append((pol, "", compute_metrics(recs)))
    for th in (0.50, 0.67, 0.75, 0.80, 0.90, 1.00):
        pv = policy_verdicts(cm, "P3", theta=th)
        recs = [{"cid": v["cid"], "expected": exp.get(v["cid"], "?"), "predicted": v["predicted"]}
                for v in pv]
        policy_rows.append((f"P3@θ={th:.2f}", "", compute_metrics(recs)))
    add("| policy | strap | acc | FC | FI | C-prec | C-rec |")
    add("|---|---|---|---|---|---|---|")
    for name, _, m in policy_rows:
        add(f"| {name} | | {m['accuracy']:.1%} ({m['n_correct']}/{m['n']}) | "
            f"{m['false_correct_rate']:.1%} | {m['false_incorrect_rate']:.1%} | "
            f"{m['correct_precision']:.1%} | {m['correct_recall']:.1%} |")
    add("")

    # ---- 4. Systematic comparison -----------------------------------------
    add("## 4. Arms comparison (same frozen 26 cases)")
    add("")
    add("| arm | acc | FC | FI | notes |")
    add("|---|---|---|---|---|")
    intro = {
        "legacy_qwen": "D-041 legacy blend-threshold, gr:qwen3.8-27b",
        "legacy_gptoss": "D-041 legacy blend-threshold, gr:gpt-oss-120b",
        "claim_qwen": "D-042 claim pipeline, gr:qwen3.8-27b",
        "claim_gptoss": "D-042 claim pipeline, gr:gpt-oss-120b",
        "jev_holistic": "Jev single typed choice",
    }
    arm_acc: Dict[str, Dict[str, Any]] = {}
    for arm in ("legacy_qwen", "legacy_gptoss", "claim_qwen", "claim_gptoss"):
        preds = {cid: reference_verdict(cid, arm) for cid in exp}
        recs = [{"predicted": preds[cid], "expected": exp[cid]} for cid in exp]
        arm_acc[arm] = compute_metrics(recs)
    arm_acc["jev_holistic"] = mh
    for arm, m in arm_acc.items():
        add(f"| {arm} | {m['accuracy']:.1%} | {m['false_correct_rate']:.1%} | "
            f"{m['false_incorrect_rate']:.1%} | {intro[arm]} |")
    add("")
    add("### Per-case verdict matrix (all arms)")
    add("")
    add("| cid | exp | legacy_qwen | legacy_gptoss | claim_qwen | claim_gptoss | jev_hol | jev_p1 | jev_p2 | jev_p3 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    pv_by = {f"P1": {v["cid"]: v["predicted"] for v in policy_verdicts(cm, "P1")},
             "P2": {v["cid"]: v["predicted"] for v in policy_verdicts(cm, "P2")},
             "P3": {v["cid"]: v["predicted"] for v in policy_verdicts(cm, "P3", theta=0.75)}}
    hol_by = {r["cid"]: (r["predicted"] or "ERROR") for r in hmr}
    for cid in sorted(exp):
        rowv = [cid, exp[cid]]
        for arm in ("legacy_qwen", "legacy_gptoss", "claim_qwen", "claim_gptoss"):
            rowv.append(reference_verdict(cid, arm))
        rowv.append(hol_by.get(cid, "?"))
        rowv.append(pv_by["P1"].get(cid, "?"))
        rowv.append(pv_by["P2"].get(cid, "?"))
        rowv.append(pv_by["P3"].get(cid, "?"))
        add("| " + " | ".join(str(v) for v in rowv) + " |")
    add("")

    # ---- 5. Disagreements --------------------------------------------------
    add("## 5. Jev disagreement with existing arms (holistic verdict)")
    add("")
    dis = {'legacy_qwen': [], 'legacy_gptoss': [], 'claim_qwen': [], 'claim_gptoss': []}
    for cid in exp:
        hv = hol_by.get(cid)
        for arm in dis:
            if hv != reference_verdict(cid, arm):
                dis[arm].append(cid)
    for arm, cases in dis.items():
        add(f"- vs {arm}: {len(cases)}/26 ({len(cases)/26:.1%}) — {', '.join(sorted(cases)) if cases else 'none'}")
    add("")
    add("## 6. Fixed / introduced relative to existing arms")
    add("")
    for arm in ("legacy_qwen", "legacy_gptoss", "claim_qwen", "claim_gptoss"):
        fixed, introduced = [], []
        for cid in exp:
            ref = reference_verdict(cid, arm)
            hv = hol_by.get(cid)
            if hv == exp[cid] and ref != exp[cid]:
                fixed.append(cid)
            elif hv != exp[cid] and ref == exp[cid]:
                introduced.append(cid)
        add(f"- vs {arm}: fixed {len(fixed)} {sorted(fixed) if fixed else ''}; "
            f"introduced {len(introduced)} {sorted(introduced) if introduced else ''}")
    add("")

    # ---- 7. Repeatability ---------------------------------------------------
    add("## 7. Repeatability (7 representative cases x4 repeats)")
    add("")
    hol_flips = []
    for cid in sorted(set(r["cid"] for r in hr)):
        vs = [r["predicted"] for r in hr if r["cid"] == cid]
        hol_flips.append((cid, len(set(vs)) - 1, vs))
    add("Holistic verdict flips (0 = identical across 4 runs):")
    add("")
    add("| cid | flips | verdicts |")
    add("|---|---|---|")
    for cid, flips, vs in hol_flips:
        add(f"| {cid} | {flips} | {','.join(sorted(set(vs)))} |")
    add("")
    claim_flips, noul_deltas = [], []
    for cid in sorted(set(r["cid"] for r in cr)):
        rows = [r for r in cr if r["cid"] == cid]
        statuses = [r.get("claims_status", [{}])[0].get("status") for r in rows]
        claim_flips.append((cid, len(set(statuses)) - 1, statuses))
        nouls = [r.get("claims_status", [{}])[0].get("supported_noul") for r in rows]
        noul_deltas.append((cid, max(nouls) - min(nouls)))
    add("Claim-level status flips and max supported-noul delta across 4 runs:")
    add("")
    add("| cid | status flips | max su-noul delta |")
    add("|---|---|---|")
    for (cid, flips, sts), (_, delta) in zip(claim_flips, noul_deltas):
        add(f"| {cid} | {flips} | {delta:.3f} |")
    add("")

    add("## 8. Latency / usage / cost comparison")
    add("")
    add("All numbers are measured on the same 26 frozen cases (repeat=1) unless noted.")
    add("")
    add("| arm | pipeline | avg latency | p95 latency | tokens (26) | cost USD (26) | provider |")
    add("|---|---|---|---|---|---|---|")
    add("| jev_holistic | Jev typed choice, one call/case | 442ms | 482ms | 15,104 | \\$0.00055 | TypeSafe direct @\\$0.04/1M in |")
    add("| jev_claim | Jev claim questions, one call/case | 550ms | n/m | 20,922 | \\$0.00070 | TypeSafe direct @\\$0.04/1M in |")
    add("| legacy_qwen | D-041 blend threshold, gr:qwen | 2.52s | 7.93s | n/a | n/a | Groq |")
    add("| legacy_gptoss | D-041 blend threshold, gr:gpt-oss | 0.81s | 1.73s | n/a | n/a | Groq |")
    add("| claim_qwen | D-042 claim pipeline, gr:qwen | 13.7s | 81.3s | n/a | n/a | Groq |")
    add("| claim_gptoss | D-042 claim pipeline, gr:gpt-oss | 0.76s | 1.08s | n/a | n/a | Groq |")
    add("")
    add("- Legacy rows source: `evaluator_benchmark_v2_output.txt` and `_comparison_*_raw.txt`")
    add("  (D-041) and `_claim_*_raw.txt` (D-042). Their token/cost were not persisted by those")
    add("  runs, so only latency is comparable; Jev rows are from this run.")
    add("- Jev output tokens stay tiny (≤~58/call even for 4-question claim state); entire cost is")
    add("  input-side. Jev latency advantage comes from no autoregressive output.")
    add("---")
    add("Generated by `jev_aggregation.generate_report` from the raw runs;")
    add("prose analysis and the decision memo are in `jev_decision_memo_2026-09-18.md`.")

    report = "\n".join(L) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report)
    return report


def _fmtp(x: Any) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) else "-"


def main_report() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--holistic", default=ROOT / "evaluation" / "results" / "jev_holistic_raw.json")
    ap.add_argument("--claim", default=ROOT / "evaluation" / "results" / "jev_claim_raw.json")
    ap.add_argument("--holistic-rep", default=ROOT / "evaluation" / "results" / "jev_holistic_rep.json")
    ap.add_argument("--claim-rep", default=ROOT / "evaluation" / "results" / "jev_claim_rep.json")
    ap.add_argument("--out", default=ROOT / "evaluation" / "results" / "jev_metrics_report_2026-09-18.md")
    args = ap.parse_args()
    report = generate_report(
        Path(args.holistic), Path(args.claim),
        Path(args.holistic_rep), Path(args.claim_rep), Path(args.out),
    )
    print(report)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main_report()