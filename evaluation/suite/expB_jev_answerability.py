"""Experiment B - Jev as an ANSWERABILITY judge, not a relevance scorer.

The reformulation: production asks "is this chunk relevant?" and thresholds the
answer. That question is too loose - a chunk can discuss the EM algorithm
without containing equation 9.70 and still score as relevant. This asks the
property we actually care about:

    "Can this question be answered using ONLY the supplied evidence?"

per the Jev guidance to replace brittle deterministic logic with explicit
judgment questions.

GROUND TRUTH IS DERIVED FROM THE WINDOW, NOT HAND-LABELLED. This is the one
design decision that differs from the original spec, and it matters:

  g076's gold chunk sits at fused rank 16. If we feed Jev the production top-12,
  that evidence is genuinely NOT in the window, so the correct answer for g076
  is NO. Labelling it YES because "the model should find it" would score a
  correct refusal as a failure. Same for g083, whose anchors are absent from the
  corpus entirely.

So for each case: build the production window, then label YES iff every gold
anchor for that case is present in it. That makes ground truth a function of the
exact input, and it is the same criterion `verify_anchor_grounding.py` validates
(140/140 resolution).

Cost: ~10 Jev holistic calls, ~INR 0.10. Judge-only; no generation, no OpenAI.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"

# Ground truth comes from `dataset.answerability`, NOT from anchor presence.
#
# Correction after the first run: deriving truth from "all gold anchors in the
# window" mislabelled g077 and g078 as YES. Their probes assert the ABSENCE of a
# specific term ('xgboost' absent, 'layer normalization' absent), so the window
# legitimately contains text about those terms - anchor presence is true while
# the answer is absent, and a lexical criterion cannot express that. Scoring Jev
# NO there was correct and was counted as a miss.
#
# Anchor presence is still REPORTED per case, because for answerable cases it
# independently confirms whether the evidence actually reached the window.
# FULL RUN: all 50 benchmark cases. Ground truth is dataset.answerability, so
# no case is hand-assigned and the threshold is never fitted to the sample it is
# scored on. The pilot's threshold (0.20, 0.40) is REPORTED for comparison but
# not used to select a verdict here.
ANSWERABLE: list[str] = []
UNANSWERABLE: list[str] = []

# Two questions per call: a categorical label for the ship decision, and a
# continuous noul so separation is visible WITHOUT committing to a threshold -
# which is the Jev guidance for "just pick the best option".
QUESTIONS = {
    "answerable": {
        "type": "choice",
        "instructions": (
            "Can the question be answered using ONLY the factual claims, "
            "equations and definitions explicitly stated in the supplied "
            "evidence chunks?\n"
            "Answer NO if:\n"
            "1. Answering would require outside facts, equations or context "
            "not present below.\n"
            "2. The evidence discusses the topic generally but omits the "
            "specific condition, quantity or derivation the question asks for.\n"
            "3. The specific entity, value or term the question names never "
            "appears in the evidence."
        ),
        "criteria": {
            "YES": (
                "The evidence explicitly contains what the question asks for, "
                "so a complete answer can be written using it alone."
            ),
            "NO": (
                "The evidence lacks the specific fact, condition or value the "
                "question asks for, or only covers the general topic."
            ),
        },
    },
    "sufficiency_noul": {
        "type": "noul",
        "instructions": (
            "How confident are you that the supplied evidence alone is enough "
            "to fully answer the question?"
        ),
    },
}


def main() -> int:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash
    import graph as graph_mod
    from jev_adapter import JevClient, format_state_holistic

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    by_id = {c["id"]: c for c in ds["questions"]}
    docstore, _ = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict

    cap = graph_mod.config.doc_grade_top_n

    # All 50 cases, labelled from the dataset rather than hand-picked.
    answerable, unanswerable = [], []
    for case in ds["questions"]:
        (unanswerable if case.get("answerability") == "unanswerable"
         else answerable).append(case["id"])
    cases = answerable + unanswerable
    print("  full run: %d answerable + %d unanswerable = %d cases"
          % (len(answerable), len(unanswerable), len(cases)))

    # --- build the frozen production window and derive ground truth ---------
    windows: dict[str, list] = {}
    truth: dict[str, str] = {}
    detail: dict[str, dict] = {}

    print("EXP B - Jev answerability judge")
    print("  window: production top-%d of 60, char-budgeted" % cap)
    print("  ground truth derived from the window itself\n")

    for cid in cases:
        docs = hybrid_retriever.hybrid_search(by_id[cid]["question"], k=60)
        budgeted, spent = [], 0
        for d in docs[:cap]:
            L = len(d.page_content)
            if budgeted and spent + L > graph_mod.config.doc_grade_char_budget:
                break
            budgeted.append(d)
            spent += L
        windows[cid] = budgeted

        case = by_id[cid]
        gold_ids = [a["chunk_id"]
                    for g in (case.get("fact_anchors") or [])
                    for a in (g.get("anchors") or [])]
        window_ids = {get_doc_hash(d) for d in budgeted}
        present = [u for u in gold_ids if u in by_uuid
                   and get_doc_hash(by_uuid[u]) in window_ids]
        all_in = bool(gold_ids) and len(present) == len(gold_ids)

        # Truth is the dataset label. Anchor presence is diagnostic only.
        truth[cid] = "NO" if case.get("answerability") == "unanswerable" else "YES"
        detail[cid] = {"gold_anchors": len(gold_ids), "anchors_in_window": len(present),
                       "all_anchors_in_window": all_in,
                       "dataset_answerability": case.get("answerability")}
        role = "answerable" if cid in ANSWERABLE else "unanswerable"
        note = ""
        if truth[cid] == "YES" and not all_in:
            note = "  <- evidence NOT in window (answerable, but unreachable)"
        elif truth[cid] == "NO" and all_in:
            note = "  <- absence probe; anchors present by design"
        print("  %-6s %-12s anchors %d/%d  truth=%-3s%s"
              % (cid, role, len(present), len(gold_ids), truth[cid], note))

    n_yes = sum(1 for c in cases if truth[c] == "YES")
    print("\n  dataset ground truth: %d answerable / %d unanswerable"
          % (n_yes, len(cases) - n_yes))
    unreachable = [c for c in answerable if not detail[c]["all_anchors_in_window"]]
    print("  answerable cases whose evidence is NOT in the window: %d %s"
          % (len(unreachable), unreachable))

    # --- ask Jev, once per case --------------------------------------------
    client = JevClient()
    rows = []
    try:
        for cid in cases:
            chunks = [d.page_content for d in windows[cid]]
            facts = [f for g in (by_id[cid].get("fact_anchors") or [])
                     for f in [a.get("anchor_text", "") for a in (g.get("anchors") or [])]]
            state = format_state_holistic(by_id[cid]["question"], facts, chunks)
            res = client.call(state=state, questions=QUESTIONS)
            row = {"case_id": cid, "truth": truth[cid],
                   "role": truth[cid] == "YES" and "answerable" or "unanswerable",
                   "anchors_in_window": detail[cid]["anchors_in_window"],
                   "gold_anchors": detail[cid]["gold_anchors"]}
            if not res.ok:
                row["error"] = res.api_failure or res.parsing_failure
                print("  %-6s ERROR %s" % (cid, str(row["error"])[:70]))
                rows.append(row)
                continue
            ans = res.response_json.get("answers", {})
            choice = str((ans.get("answerable") or {}).get("choice", "")).upper()
            noul = (ans.get("sufficiency_noul") or {}).get("noul")
            probs = (ans.get("answerable") or {}).get("probabilities", {})
            conf = (ans.get("answerable") or {}).get("confidence")
            row.update({"choice": choice, "noul": noul, "probabilities": probs,
                        "confidence": conf, "input_tokens": res.meta.input_tokens,
                        "cost_usd": res.meta.cost_usd})
            ok = choice == truth[cid]
            row["correct"] = ok
            print("  %-6s truth=%-3s jev=%-3s noul=%s conf=%s  %s"
                  % (cid, truth[cid], choice or "?", noul, conf,
                     "ok" if ok else "MISS"))
            rows.append(row)
    finally:
        client.close()

    scored = [r for r in rows if "choice" in r]
    trip = [r for r in scored if r["role"] == "answerable"]
    neg = [r for r in scored if r["role"] == "unanswerable"]
    t_ok = sum(1 for r in trip if r["correct"])
    n_ok = sum(1 for r in neg if r["correct"])
    spent = sum(r.get("cost_usd") or 0 for r in rows)

    print("\n" + "=" * 66)
    print("EXP B SUMMARY")
    print("=" * 66)
    print("  answerable correct: %d/%d" % (t_ok, len(trip)))
    print("  unanswerable correct: %d/%d" % (n_ok, len(neg)))
    print("  errors            : %d" % len([r for r in rows if "error" in r]))
    print("  total cost        : $%.6f  (~INR %.3f, estimated)" % (spent, spent * 83))

    if trip and neg:
        yes_noul = [r["noul"] for r in trip if r.get("noul") is not None]
        no_noul = [r["noul"] for r in neg if r.get("noul") is not None]
        if yes_noul and no_noul:
            print("\n  noul separation (no threshold needed to read this):")
            print("    YES cases mean noul = %.3f" % (sum(yes_noul) / len(yes_noul)))
            print("    NO  cases mean noul = %.3f" % (sum(no_noul) / len(no_noul)))
            print("    gap = %.3f" % (sum(yes_noul)/len(yes_noul) - sum(no_noul)/len(no_noul)))
            for r in sorted(scored, key=lambda x: (x.get("noul") is None, -(x.get("noul") or 0))):
                print("      %-6s %-3s noul=%s" % (r["case_id"], r["choice"],
                                                   r.get("noul")))

    ship = t_ok == len(trip) and n_ok == len(neg)
    print()
    if ship:
        print("  SHIP CRITERION MET. Wire into evidence_gate.py.")
    else:
        print("  SHIP CRITERION NOT MET.")
        if n_ok < len(neg):
            print("  -> permissive on absence: cannot gate refusals.")
        if t_ok < len(trip):
            print("  -> over-conservative: repeats 4o-mini's false-abstain error.")

    (RESULTS / "expB_jev_answerability_full50_2026-10-03.json").write_text(
        json.dumps({"window": cap, "ground_truth": truth, "detail": detail,
                    "rows": rows}, indent=2), encoding="utf-8")
    print("\nwrote expB_jev_answerability_full50_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())