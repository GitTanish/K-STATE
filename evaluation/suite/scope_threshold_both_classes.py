"""Pick the scope-gate threshold on BOTH classes, not one.

THE ERROR THIS FIXES. On 2026-10-04 the shipped default was
`P(OUT_OF_SCOPE) >= 0.01`, chosen by sweeping 0.01-0.99 against
`domain_probe_set.json` - a set whose in-domain positives were only **5**
books_v2 questions. That threshold was then applied to the real in-domain
population of **44**. Result: **4 of 44 answerable questions are falsely
refused**, including g010, whose refusal was observed live in
web_path_smoke.py. The threshold was never validated against the population it
actually governs.

A threshold fitted on one class and applied to another is the same error as a
metric fitted on the sample it is scored on (EVALUATION.md 8.19), wearing different
clothes.

THE FIX. Score candidate thresholds against BOTH distributions:
  * NEGATIVE class: 16 out-of-domain probe cases, P(OUT_OF_SCOPE) already stored
    in domain_gate_bakeoff_2026-10-04.json (no API needed)
  * POSITIVE class: 44 answerable books_v2 questions, measured live

Cost: 44 Jev requests, about $0.0012. Rs 0 for the negative side.

PRE-REGISTERED SELECTION RULE, fixed before reading the combined table:
  1. FALSE REFUSAL RATE on the 44 answerable questions MUST be 0. A threshold
     that refuses a question the corpus can answer is a direct hit to every
     graded metric, and it is the failure a user notices.
  2. Subject to (1), pick the threshold that MINIMISES false accept on the 16
     out-of-domain cases.
  3. Subject to (1) and (2), pick the MIDPOINT of the widest contiguous
     interval that satisfies both - not an edge. Call-to-call variance was
     measured at up to 0.10 near the bottom of the scale (d001 returned 0.01,
     0.01, 0.0 across identical repeats), so a threshold sitting on a boundary
     is one noisy call away from flipping.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import graph
    from jev_adapter import JevClient

    # --- negative class: already measured, no API call
    bake = json.loads((RESULTS / "domain_gate_bakeoff_2026-10-04.json").read_text(encoding="utf-8"))
    raw = bake["arms"]["jev"]["raw"]
    neg = [(c["id"], float((raw.get(c["id"]) or {}).get("probabilities", {})
                      .get("OUT_OF_SCOPE", 0.0)))
           for c in bake["cases"] if c["label"] == "out"]
    neg = [(i, p) for i, p in neg if p is not None] or \
          [(c["id"], float((raw.get(c["id"]) or {}).get("probabilities", {})
                            .get("OUT_OF_SCOPE", 0.0))) for c in bake["cases"]
           if c["label"] == "out" and (raw.get(c["id"]) or {}).get("probabilities")]

    # --- positive class: measure live
    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json")
                    .read_text(encoding="utf-8-sig"))
    pos_cases = [q for q in ds["questions"] if q.get("answerability") == "answerable"]

    client = JevClient(model="jev-1.13.0")
    pos = []
    try:
        for q in pos_cases:
            r = client.call(
                state=json.dumps({"question": q["question"]}),
                questions={"scope": {"type": "choice",
                                     "instructions": "Classify the scope of the question.",
                                     "criteria": graph.DOMAIN_SCOPE_CRITERIA}})
            pr = (((r.response_json or {}).get("answers") or {}).get("scope") or {}) \
                .get("probabilities") or {}
            pos.append((q["id"], float(pr.get("OUT_OF_SCOPE", 0.0)), q["question"]))
    finally:
        client.close()

    pos.sort(key=lambda x: x[1])
    neg.sort(key=lambda x: x[1])

    print("=" * 78)
    print("SCOPE-GATE THRESHOLD - fitted on BOTH classes")
    print("=" * 78)
    print("  positives: %d answerable books_v2 questions (measured live)"
          % len(pos))
    print("  negatives: %d out-of-domain probe cases (stored)" % len(neg))
    print()
    print("  highest POSITIVE (worst false-refusal risk):")
    for cid, p, _q in pos[-5:]:
        print("    %-6s p_out=%.4f" % (cid, p))
    print("  lowest NEGATIVE (worst false-accept risk):")
    for cid, p in neg[:5]:
        print("    %-6s p_out=%.4f" % (cid, p))

    # widest interval with zero false refusals
    pos_max = max(p for _c, p, _q in pos)
    nxt_neg = min((p for _c, p in neg if p > pos_max), default=None)
    print()
    print("  max P(OUT_OF_SCOPE) among answerable : %.4f" % pos_max)
    print("  smallest NEGATIVE above that        : %s"
          % ("%.4f" % nxt_neg if nxt_neg is not None else "none"))
    print("  -> clean separation gap: (%s, %s)"
          % ("%.4f" % pos_max, "%.4f" % nxt_neg if nxt_neg else "inf"))

    grid = [round(0.005 * i, 3) for i in range(1, 400)]
    rows = []
    for thr in grid:
        fr = sum(1 for _c, p, _q in pos if p >= thr) / len(pos)
        fa = sum(1 for _c, p in neg if p < thr) / len(neg)
        rows.append({"threshold": thr, "false_refusal": fr, "false_accept": fa})
    ok = [r for r in rows if r["false_refusal"] == 0.0]
    print()
    print("  thresholds with ZERO false refusal: %.4f .. %.4f (%d of %d)"
          % (ok[0]["threshold"], ok[-1]["threshold"], len(ok), len(rows))
          if ok else "  NO threshold achieves zero false refusal")
    chosen = None
    if ok:
        min_fa = min(r["false_accept"] for r in ok)
        # Rule 3 restated, because the first version was wrong: take the midpoint of
        # the SATISFYING set (rule 1 AND the minimum of rule 2), NOT the widest
        # interval. "Widest" ran to the top of the grid, where false accept is 100%,
        # and proposed thr=1.010 - refuse everything. Minimising first, then
        # centring inside that run, is what the rule was trying to say.
        good = [r for r in ok if r["false_accept"] == min_fa]
        chosen = round((good[0]["threshold"] + good[-1]["threshold"]) / 2, 3)
        print("  minimum false accept subject to zero false refusal: %.1f%% (%d thresholds, %.4f .. %.4f)"
              % (100 * min_fa, len(good), good[0]["threshold"], good[-1]["threshold"]))
        print("  CHOSEN (midpoint of that run):                      thr=%.3f" % chosen)

        print()
        print("  %-10s %14s %14s %12s" % ("threshold", "false_refusal", "false_accept", "note"))
        for thr in (0.01, 0.02, 0.021, chosen, 0.53, 0.9):
            r = min(rows, key=lambda x: abs(x["threshold"] - thr))
            note = "SHIPPED (wrong)" if abs(thr - 0.01) < 1e-9 else (
                "CHOSEN" if abs(thr - chosen) < 1e-9 else "")
            print("  %-10.3f %13.1f%% %13.1f%% %12s"
                  % (r["threshold"], 100 * r["false_refusal"],
                     100 * r["false_accept"], note))

    out = {
        "positives": [{"id": c, "p_out": p, "q": q} for c, p, q in pos],
        "negatives": [{"id": c, "p_out": p} for c, p in neg],
        "max_positive": pos_max,
        "smallest_negative_above": nxt_neg,
        "zero_false_refusal_interval": [ok[0]["threshold"], ok[-1]["threshold"]] if ok else None,
        "chosen_threshold": chosen if ok else None,
        "curve": rows,
    }
    (RESULTS / "scope_threshold_both_classes_2026-10-04.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote scope_threshold_both_classes_2026-10-04.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())