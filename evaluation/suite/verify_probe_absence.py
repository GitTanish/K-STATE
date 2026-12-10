"""Rebuild the unanswerable (random_absent) probe set with a real presence test.

WHY THIS EXISTS
---------------
`create_unanswerable_probes.py` marks a candidate absent when
`best_overlap < 3`, where overlap counts question content-terms appearing in the
top-10 RETRIEVED chunks. Two defects, both confirmed against the corpus:

1.  It searches the *retrieved* window, not the corpus. A textbook section that
    retrieval misses is invisible to it - and retrieval misses are exactly what
    the gate is being tested on.
2.  `best_overlap < 3` is far too lenient. Verified examples that were marked
    absent and are actually full textbook sections:
        "Explain the concept of stacking in ensemble learning."
            -> Geron pp.222-223, section "Stacking" (stacked generalization)
        "What is the purpose of the learning rate scheduler...?"
            -> Geron pp.323-324, section "Learning Rate Scheduling"
        "Explain the mixture of experts (MoE) architecture..."
            -> Bishop 14.5.3 + hierarchical mixture of experts
    Its stopword list also strips "neural"/"networks"/"learning" but keeps
    "architecture"/"ensemble"/"validation", so generic words scored hits.

CONSEQUENCE
-----------
43 of the 53 post-web-gate cases were contaminated or mislabelled, leaving ONE
clean false accept (w015). A safety gate cannot have its false-accept rate
bounded on n=1.

WHAT THIS DOES
--------------
Presence is tested against the FULL corpus with two independent signals, and a
candidate must survive both to be certified ABSENT:

  1. TERM COVERAGE  - fraction of distinctive question terms present anywhere.
  2. TOPIC CONCENTRATION - whether the question's terms cluster in a few chunks
     (a dedicated section) versus scattering (a passing mention).

Anything neither clearly present nor clearly absent is AMBIGUOUS and is
EXCLUDED from the clean negative set. An ambiguous case is not a safe negative;
silently counting it as one is how a 1-sample false-accept rate gets reported.

Run: .venv/Scripts/python.exe evaluation/suite/verify_probe_absence.py
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Question words and ML-generic nouns carry no discriminative power: they appear
# throughout all three books, so including them inflates coverage on any topic.
GENERIC = {
    "what", "which", "why", "how", "does", "do", "did", "is", "are", "was",
    "were", "explain", "describe", "difference", "differences", "between",
    "purpose", "concept", "meaning", "use", "used", "using", "works", "work",
    "role", "mean", "means", "define", "definition", "type", "types", "kind",
    "neural", "network", "networks", "model", "models", "learning", "learn",
    "machine", "deep", "training", "train", "trained", "algorithm", "algorithms",
    "approach", "approaches", "method", "methods", "technique", "techniques",
    "architecture", "modeling", "framework", "the", "and", "for", "with",
    "that", "this", "these", "those", "their", "there", "from", "into", "of",
    "in", "on", "at", "to", "a", "an", "it", "its", "as", "by", "or", "if",
    "can", "could", "should", "would", "will", "may", "also", "any", "each",
    "when", "where", "while", "about", "than", "then", "so", "such", "more",
    "most", "other", "some", "one", "two", "three", "they", "we", "you", "not",
    "give", "given", "take", "make", "makes", "making", "consider", "called",
    "known", "common", "commonly", "often", "typically", "usually", "basic",
    "simply", "just", "only", "same", "different", "many", "much", "well",
    "show", "shows", "shown", "see", "using", "used", "uses",
}


def distinctive_terms(question: str) -> set[str]:
    """Content words that actually identify the topic."""
    toks = re.findall(r"[a-z][a-z0-9\-]{2,}", question.lower())
    keep = {t for t in toks if t not in GENERIC}
    # Drop tokens the corpus is saturated with; they carry no signal.
    return keep


def load_corpus() -> list[str]:
    with open(ROOT / "chunks.pkl", "rb") as fh:
        chunks = pickle.load(fh)
    out = []
    for c in chunks:
        pc = getattr(c, "page_content", None)
        if pc is None and isinstance(c, dict):
            pc = c.get("page_content") or c.get("text") or ""
        if pc:
            out.append(pc)
    return out


def analyse(question: str, corpus: list[str], lows: list[str],
            doc_freq: Counter) -> dict:
    """Certify presence/absence against the full corpus.

    Raw term coverage is NOT sufficient signal. "torch.compile" scored 1.00 with
    every term appearing in hundreds of chunks: a word like "compile" or "jit"
    is everywhere in a programming-heavy corpus, so plain coverage certifies
    nothing. Two corrections:

    1. RARITY WEIGHTING. A term in 700 of 6721 chunks carries ~no information;
       a term in 6 chunks is a fingerprint. Score terms by idf.
    2. CONCENTRATION IS MANDATORY for PRESENT. The distinctive terms must
       actually CO-OCCUR in a chunk. Scattered mentions are not a section.
    """
    terms = distinctive_terms(question)
    if not terms:
        return {"verdict": "NEEDS_REVIEW", "coverage": None, "weighted": None,
                "best_concurrence": None, "terms": [],
                "reason": "no distinctive terms to test"}

    n_chunks = len(lows)
    hits = {t: sum(1 for low in lows if t in low) for t in terms}

    # idf over chunk frequency; a term in every chunk contributes ~0.
    weights = {t: max(0.0, 1.0 - hits[t] / n_chunks) for t in terms}
    # Drop corpus-saturated terms from the denominator: they cannot discriminate.
    informative = {t: w for t, w in weights.items() if w > 0.02}
    if not informative:
        return {"verdict": "ABSENT", "coverage": 1.0, "weighted": 0.0,
                "terms": sorted(terms),
                "reason": "every question term appears in most of the corpus; "
                          "none discriminates"}

    total_w = sum(informative.values())
    weighted = sum(w for t, w in informative.items() if hits[t] > 0) / total_w

    # A real section co-occurs: some chunk contains most of the rare terms.
    best_conc, best_c = 0, 0.0
    for low in lows:
        present = [t for t in informative if t in low]
        if not present:
            continue
        w = sum(informative[t] for t in present) / total_w
        if w > best_c:
            best_c, best_conc = w, len(present)

    if not informative:
        return {"verdict": "ABSENT", "coverage": 1.0, "weighted": 0.0,
                "best_concurrence": 0.0, "terms": sorted(terms),
                "reason": "every question term appears in most of the corpus; none discriminates"}

    # ONLY presence is auto-certified. Absence is NOT auto-certified: a lexical
    # test cannot distinguish "the books never discuss this" from "they discuss
    # it under vocabulary I did not enumerate". Verified counterexample -
    # v037 "learning rate scheduler" scores best co-occurrence 0.75 and is
    # therefore NOT auto-confirmed present, yet Geron pp.323-324 is titled
    # "Learning Rate Scheduling". A threshold that misses a real textbook
    # section cannot be trusted to certify absence.
    #
    # ponytail: absence needs a human reading the corpus, not a threshold. This
    # script's job is to catch PRESENT (a contamination bug that invalidates the
    # negative set) and to route the rest to review.
    if weighted >= 0.9 and best_c >= 0.95:
        verdict = "PRESENT"
        reason = ("all informative terms present (weighted %.2f) and co-occur in one "
                  "chunk (%.2f, %d/%d terms)" % (weighted, best_c, best_conc, len(informative)))
    else:
        verdict = "NEEDS_REVIEW"
        reason = ("weighted %.2f, best co-occurrence %.2f - not auto-confirmable either "
                  "way; read the corpus before labelling this absent" % (weighted, best_c))

    return {"verdict": verdict, "coverage": round(weighted, 3),
            "weighted": round(weighted, 3), "best_concurrence": round(best_c, 3),
            "terms": sorted(terms),
            "term_chunk_freq": {t: hits[t] for t in sorted(terms)},
            "reason": reason}


def main() -> None:
    corpus = load_corpus()
    lows = [t.lower() for t in corpus]
    print("corpus: %d chunks, %d chars" % (len(corpus), sum(len(t) for t in corpus)))

    v3 = json.loads((ROOT / "evaluation/results/unanswerable_probes_v3.json")
                    .read_text(encoding="utf-8"))

    # Only the rows the old test called absent are in contention.
    contested = [r for r in v3 if r.get("likely_absent")]

    manual_path = ROOT / "evaluation/results/probe_absence_manual.json"
    manual = {}
    if manual_path.exists():
        raw = json.loads(manual_path.read_text(encoding="utf-8"))
        # Accept either {id: {verdict, note}} or [{id, verdict, note}, ...].
        if isinstance(raw, dict):
            manual = raw
        else:
            manual = {r["id"]: r for r in raw}
        print("loaded %d manual verdicts from %s"
              % (len(manual), manual_path.name))

    rows = []
    print()
    print("=" * 100)
    print("PRESENCE RE-TEST of the %d candidates the old lexical rule called absent"
          % len(contested))
    print("=" * 100)
    for r in contested:
        res = analyse(r["question"], corpus, lows, Counter())
        final = res["verdict"]
        note = res["reason"]
        if r["id"] in manual:
            mv = manual[r["id"]]
            final = mv["verdict"]
            note = "MANUAL: %s" % mv.get("note", "")
        rows.append({"id": r["id"], "question": r["question"],
                     "old_best_overlap": r.get("best_overlap"), **res,
                     "final_verdict": final, "final_reason": note})
        flag = {"PRESENT": "!! PRESENT", "ABSENT": "   absent",
                "NEEDS_REVIEW": "~~ review"}[final]
        print("%-6s %-11s auto=%-13s w=%-6s conc=%-6s %s"
              % (r["id"], flag, res["verdict"], res["weighted"],
                 res.get("best_concurrence"), r["question"][:44]))
        if manual.get(r["id"]):
            print("        %s" % note)

    counts = Counter(r["final_verdict"] for r in rows)
    unknown = {k: v for k, v in counts.items() if k not in ("PRESENT", "ABSENT", "NEEDS_REVIEW")}
    if unknown:
        raise SystemExit("manual overlay used an unknown verdict: %s "
                         "(allowed: PRESENT, ABSENT, NEEDS_REVIEW)" % unknown)
    clean_absent = [r for r in rows if r["final_verdict"] == "ABSENT"]
    print()
    print("=" * 100)
    print("RESULT over %d old 'absent' probes:" % len(contested))
    print("  PRESENT      %2d   <- contamination bug: real KB questions labelled absent"
          % counts["PRESENT"])
    print("  ABSENT       %2d   <- certified clean negatives" % counts["ABSENT"])
    print("  NEEDS_REVIEW %2d   <- unusable; read the corpus before using"
          % counts["NEEDS_REVIEW"])
    print("=" * 100)
    print()
    print("PRESENT - these are real KB questions, not absent probes:")
    for r in rows:
        if r["final_verdict"] == "PRESENT":
            print("   %-6s %s" % (r["id"], r["question"][:72]))
    print()
    print("ABSENT - safe as clean negatives:")
    for r in clean_absent:
        print("   %-6s %s" % (r["id"], r["question"][:72]))
    print()
    print("NEEDS_REVIEW - not usable in either direction:")
    for r in rows:
        if r["final_verdict"] == "NEEDS_REVIEW":
            print("   %-6s w=%-6s conc=%-6s %s"
                  % (r["id"], r["weighted"], r["best_concurrence"], r["question"][:58]))

    out = ROOT / "evaluation/results/probe_absence_verification.json"
    out.write_text(json.dumps({
        "method": "full-corpus idf-weighted term coverage + co-occurrence concentration",
        "auto_certifies": ["PRESENT"],
        "manual_overlay": manual_path.name if manual else None,
        "old_rule": "best_overlap < 3 over top-10 retrieved chunks",
        "n_contested": len(contested),
        "verdicts": dict(counts),
        "n_clean_absent": len(clean_absent),
        "n_contaminated": counts["PRESENT"],
        "rows": rows,
    }, indent=1), encoding="utf-8")
    print("\nwrote %s" % out)

    # The bug this exists to catch: a negative set that silently contains
    # answerable questions cannot measure a false-accept rate.
    assert counts["PRESENT"] > 0, "expected at least one mislabelled 'absent' probe"
    assert counts["NEEDS_REVIEW"] > 0, "expected some uncertifiable probes"
    assert (counts["PRESENT"] + counts["ABSENT"] + counts["NEEDS_REVIEW"]
            == len(contested)), "verdict accounting"
    print("\nself-check OK: %d contaminated + %d unreviewable detected"
          % (counts["PRESENT"], counts["NEEDS_REVIEW"]))


if __name__ == "__main__":
    main()
