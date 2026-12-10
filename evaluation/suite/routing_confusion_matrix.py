"""Routing confusion matrix: eval_each_doc vs noul across all 44 answerable cases.

The noul router is a routing-policy change, not a safety addition. Before wiring
it, compare it case-by-case against the measured, frozen eval_each_doc signal.

Run: .venv/Scripts/python.exe evaluation/suite/routing_confusion_matrix.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
THRESHOLD = 0.3


def main() -> None:
    # Load eval_each_doc decisions from the production artifact
    gen = json.load(open(RESULTS / "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", encoding="utf-8"))
    ARM = "corrective_prioritized_norefine_enumerate"
    eval_decisions = {}
    for c in gen["cases"]:
        if c.get("answerability") != "answerable":
            continue
        a = (c.get("answers") or {}).get(ARM) or {}
        eval_decisions[c["case_id"]] = a.get("gate_decision", "UNKNOWN")

    # Load noul scores from the gate validation
    gate = json.load(open(RESULTS / "gate_expanded_71_2026-10-07.json", encoding="utf-8"))
    noul_scores = {}
    for r in gate["rows"]:
        if r["answerability"] == "answerable":
            noul_scores[r["case_id"]] = r["noul"]

    # Build confusion matrix
    # eval_each_doc: CORRECT (KB), AMBIGUOUS/INCORRECT (web)
    # noul: > 0.3 (KB), <= 0.3 (web)
    matrix = {
        "agree_kb": [],      # eval=CORRECT, noul>0.3
        "agree_web": [],     # eval=AMBIGUOUS/INCORRECT, noul<=0.3
        "disagree_kb_to_web": [],  # eval=CORRECT, noul<=0.3 (router sends KB case to web)
        "disagree_web_to_kb": [],  # eval=AMBIGUOUS/INCORRECT, noul>0.3 (router sends web case to KB)
    }

    for cid in sorted(eval_decisions):
        ev = eval_decisions[cid]
        noul = noul_scores.get(cid)
        if noul is None:
            continue
        noul_kb = noul > THRESHOLD
        # GENERATE and RETRY_LOCAL are both KB paths; ABSTAIN is refusal
        eval_kb = ev in ("GENERATE", "RETRY_LOCAL")

        if eval_kb and noul_kb:
            matrix["agree_kb"].append(cid)
        elif not eval_kb and not noul_kb:
            matrix["agree_web"].append(cid)
        elif eval_kb and not noul_kb:
            matrix["disagree_kb_to_web"].append((cid, noul, ev))
        else:
            matrix["disagree_web_to_kb"].append((cid, noul, ev))

    print("=" * 78)
    print("ROUTING CONFUSION MATRIX: eval_each_doc vs noul (44 answerable cases)")
    print("=" * 78)
    print()
    print(f"  agree KB    (eval=CORRECT,    noul>0.3): {len(matrix['agree_kb']):2}")
    print(f"  agree WEB   (eval=AMBIG/INCOR, noul≤0.3): {len(matrix['agree_web']):2}")
    print(f"  DISAGREE KB→WEB (eval=CORRECT, noul≤0.3): {len(matrix['disagree_kb_to_web']):2}")
    print(f"  DISAGREE WEB→KB (eval=AMBIG,   noul>0.3): {len(matrix['disagree_web_to_kb']):2}")
    print()

    total = sum(len(v) for v in matrix.values())
    agreements = len(matrix["agree_kb"]) + len(matrix["agree_web"])
    disagreements = len(matrix["disagree_kb_to_web"]) + len(matrix["disagree_web_to_kb"])
    print(f"  agreement: {agreements}/{total} = {agreements/total:.1%}")
    print(f"  disagreement: {disagreements}/{total} = {disagreements/total:.1%}")
    print()

    if matrix["disagree_kb_to_web"]:
        print("  KB→WEB disagreements (router sends KB case to web):")
        for cid, noul in matrix["disagree_kb_to_web"]:
            print(f"    {cid}  noul={noul:.3f}  eval={eval_decisions[cid]}")
        print()

    if matrix["disagree_web_to_kb"]:
        print("  WEB→KB disagreements (router sends web case to KB):")
        for cid, noul in matrix["disagree_web_to_kb"]:
            print(f"    {cid}  noul={noul:.3f}  eval={eval_decisions[cid]}")
        print()

    # Impact assessment
    print("=" * 78)
    print("IMPACT ASSESSMENT")
    print("=" * 78)
    print()
    print(f"  If noul replaces eval_each_doc:")
    print(f"    {len(matrix['agree_kb'])} cases stay on KB (correct)")
    print(f"    {len(matrix['agree_web'])} cases stay on web (correct)")
    print(f"    {len(matrix['disagree_kb_to_web'])} cases move KB→web (RISK: was working)")
    print(f"    {len(matrix['disagree_web_to_kb'])} cases move web→KB (RISK: was on web)")
    print()
    print(f"  Net routing change: {disagreements} cases ({disagreements/total:.1%})")

    out = RESULTS / "routing_confusion_matrix_2026-10-07.json"
    out.write_text(json.dumps({
        "threshold": THRESHOLD,
        "matrix": {k: v for k, v in matrix.items()},
        "noul_scores": noul_scores,
        "eval_decisions": eval_decisions,
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
