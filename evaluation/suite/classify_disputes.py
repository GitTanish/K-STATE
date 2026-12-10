"""Classify the disputed sentences: real claims vs artefacts of the sentence splitter.

The dispute list contained sentences like "3." and "2." - bare markdown list
markers emitted by the enumerate prompt's numbered output. A splitter that treats
those as independently evaluable claims manufactures disagreements that no judge
caused.

Run: .venv/Scripts/python.exe evaluation/suite/classify_disputes.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])")

# A "real" sentence must contain at least one alphabetic token of length >= 3
REAL_TOKEN = re.compile(r"[A-Za-z]{3,}")
LIST_MARKER = re.compile(r"^\s*(?:\d+[\.\)]|[-*•‣◦o]|[IVXLC]+[\.\)]|[A-Za-z][\.\)])\s*$")


def main() -> None:
    exp = json.loads((RESULTS / "claim_removal_corrected_2026-10-07.json").read_text(encoding="utf-8"))
    props = exp["proposals"]

    artefact = []
    real = []
    for cid, p in props.items():
        sents = p["sentences"]
        verd = {int(k): v for k, v in p["verdicts"].items()}
        for i, v in verd.items():
            if v not in ("MISSING", "CONTRADICTED", "PARTIAL"):
                continue
            s = sents[i]
            is_marker = bool(LIST_MARKER.match(s))
            has_content = len(REAL_TOKEN.findall(s)) >= 2
            rec = (cid, i, v, s)
            if is_marker or not has_content:
                artefact.append(rec)
            else:
                real.append(rec)

    total = len(artefact) + len(real)
    print("=" * 78)
    print("DISPUTE CLASSIFICATION — artefact vs real claim")
    print("=" * 78)
    print(f"  total disputed sentence-verdicts: {total}")
    print(f"  splitter artefacts (list markers / no content): {len(artefact)} "
          f"= {len(artefact)/total:.1%}")
    print(f"  real content sentences: {len(real)} = {len(real)/total:.1%}")
    print()
    print("  Artefact examples:")
    for cid, i, v, s in artefact[:12]:
        print(f"    {cid}[{i}] {v}: {s!r}")
    print()
    print("  Real disputed claims (these are the only genuine disagreements):")
    for cid, i, v, s in real:
        print(f"    {cid}[{i}] {v}: {s[:110]}")

    # How many CASES have at least one real dispute?
    cases_artefact_only = set()
    cases_real = set()
    for cid, i, v, s in artefact:
        cases_artefact_only.add(cid)
    for cid, i, v, s in real:
        cases_real.add(cid)
    cases_real_only = cases_real - cases_artefact_only
    print()
    print("=" * 78)
    print("PER-CASE")
    print("=" * 78)
    print(f"  cases with at least one REAL disputed claim:     {len(cases_real)} "
          f"-> {sorted(cases_real)}")
    print(f"  ...of which also had artefact-only disputes:    "
          f"{len(cases_real & cases_artefact_only)}")
    print(f"  cases whose disputes are ALL artefacts:         {len(cases_artefact_only - cases_real)} "
          f"-> {sorted(cases_artefact_only - cases_real)}")

    out = RESULTS / "dispute_classification_2026-10-07.json"
    out.write_text(json.dumps({
        "total_disputed": total,
        "artefacts": len(artefact),
        "real_claims": len(real),
        "artefact_share": round(len(artefact) / total, 4) if total else 0,
        "real": [{"case_id": c, "idx": i, "verdict": v, "sentence": s} for c, i, v, s in real],
        "artefact_examples": [{"case_id": c, "idx": i, "verdict": v, "sentence": s}
                              for c, i, v, s in artefact],
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
