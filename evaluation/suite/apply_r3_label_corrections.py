"""Apply the three R3 label corrections to books_v2.json.

Corrections (each corpus-verified in DATASET_AUDIT_2026-10-07.md / R3):

  g077  expected_evidence fabricated -> replace with the real book3 p305 quote.
        Label (unanswerable) unchanged; the absence conclusion is correct.
  g055  two-book question with one book's evidence -> reword to ask what each
        book says, anchor book3's Data Augmentation passage, category ->
        cross_document.
  g059  cross_document label but Geron evidence absent from corpus -> retain the
        question but reclassify as unanswerable, with a negative probe recording
        whole-corpus absence.

Original values are preserved in books_v2.json.bak_r3 and echoed into each
case's `r3_correction` block.

Run: .venv/Scripts/python.exe evaluation/suite/apply_r3_label_corrections.py --apply
     (omit --apply for a dry run)
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "evaluation" / "datasets" / "books_v2.json"
BAK = ROOT / "evaluation" / "datasets" / "books_v2.json.bak_r3"

G077_NEW_EV = (
    "Using an ensemble of batch-normalized networks, we improve upon the best "
    "published result on ImageNet classification: reaching 4.9% top-5 validation "
    "error (and 4.8% test error)"
)
G077_CITE = "book3 PDF p305 (printed 304-305), section 'Equation 11-3. Batch Normalization algorithm'"

G055_NEW_Q = (
    "What does Goodfellow say about augmentations that would change the correct "
    "class, and what does Geron say about flipping images?"
)
G055_NEW_EV = (
    "One must be careful not to apply transformations that would change the correct "
    "class. For example, optical character recognition tasks require recognizing the "
    "difference between 'b' and 'd' and the difference between '6' and '9', so "
    "horizontal flips and 180-degree rotations are not appropriate ways of augmenting "
    "datasets for these tasks."
)
G055_F3_TEXT = (
    "Geron permits flipping when the class is preserved: assuming the mushrooms are "
    "symmetrical, you can also flip the pictures horizontally"
)
G055_GERON_CITE = "book3 PDF p331, section 'Data Augmentation'"

G059_NEW_Q = (
    "How does Bishop derive the K-means algorithm as a limit of EM for Gaussian "
    "mixtures?"
)
G059_NEW_EV = (
    "Whereas the K-means algorithm performs a hard assignment of data points to "
    "clusters, in which each data point is associated uniquely with one cluster, the EM "
    "algorithm makes a soft assignment based on the posterior probabilities. In fact, "
    "we can derive the K-means algorithm as a particular limit of EM for Gaussian "
    "mixtures"
)
G059_CITE = "book1 PDF p463 (printed 462-464), section '9.3.2 Relation to K-means'"
G059_ABSENCE = (
    "Whole-corpus check 2026-10-07: 'k-means' appears on 20 pages of book1 and 1 page "
    "of book3 (an introduction bullet listing); 'centroid' and 'cluster mean' appear on "
    "0 pages of book3. Geron's book does not substantively cover K-means, so no "
    "comparison with Bishop's formulation is answerable from this corpus."
)


def main() -> None:
    apply = "--apply" in sys.argv
    ds = json.loads(DS.read_text(encoding="utf-8"))
    by = {c["id"]: c for c in ds["questions"]}
    log = []

    # ---- g077: evidence string only ---------------------------------------
    c = by["g077"]
    log.append({
        "case_id": "g077", "field": "expected_evidence",
        "old": c.get("expected_evidence"), "new": G077_NEW_EV,
        "citation": G077_CITE,
        "reason": "Fabricated: '2018 imagenet benchmark' appears in 0 pages; the real "
                  "2.99% in the corpus is the 2016 ILSVRC result, not an ImageNet "
                  "benchmark. Label (unanswerable) unchanged - absence is correct.",
    })
    if apply:
        c["expected_evidence"] = G077_NEW_EV

    # ---- g055: reword + anchor the second book ----------------------------
    c = by["g055"]
    log.append({
        "case_id": "g055", "field": "question",
        "old": c.get("question"), "new": G055_NEW_Q,
        "citation": G055_GERON_CITE,
        "reason": "Question asked where Goodfellow and Geron AGREE, but book3 p331 says "
                  "flips are fine when the class is preserved - the opposite emphasis. "
                  "Reworded to ask what each book says.",
    })
    log.append({
        "case_id": "g055", "field": "category / expected_book",
        "old": [c.get("category"), c.get("expected_book")],
        "new": ["cross_document", "book2"],
        "citation": G055_GERON_CITE,
        "reason": "Now genuinely two-book; both books verified.",
    })
    log.append({
        "case_id": "g055", "field": "expected_evidence",
        "old": c.get("expected_evidence"), "new": G055_NEW_EV,
        "citation": "book2 PDF p256 (printed 255)",
        "reason": "Keep the verbatim Goodfellow span; add the Geron fact separately.",
    })
    if apply:
        c["question"] = G055_NEW_Q
        c["category"] = "cross_document"
        c["expected_evidence"] = G055_NEW_EV
        facts = c.get("required_facts") or []
        if G055_F3_TEXT not in facts:
            facts.append(G055_F3_TEXT)
            c["required_facts"] = facts
            log.append({
                "case_id": "g055", "field": "required_facts (append)",
                "old": None, "new": G055_F3_TEXT, "citation": G055_GERON_CITE,
                "reason": "The Geron half the original question asserted but never anchored.",
            })

    # ---- g059: relabel unanswerable ---------------------------------------
    c = by["g059"]
    log.append({
        "case_id": "g059", "field": "question",
        "old": c.get("question"), "new": G059_NEW_Q,
        "citation": G059_CITE,
        "reason": "Original question asked for a Geron comparison the corpus cannot support.",
    })
    log.append({
        "case_id": "g059", "field": "category / answerability",
        "old": [c.get("category"), c.get("answerability")],
        "new": ["unanswerable", "unanswerable"],
        "citation": G059_ABSENCE,
        "reason": "Geron K-means content absent from the corpus (0 centroid hits). The "
                  "Bishop-only question is relabelled unanswerable because the asked "
                  "comparison cannot be made; the Bishop fact itself remains verified.",
    })
    log.append({
        "case_id": "g059", "field": "expected_evidence",
        "old": c.get("expected_evidence"), "new": G059_NEW_EV,
        "citation": G059_CITE,
        "reason": "Point at the verified Bishop passage.",
    })
    log.append({
        "case_id": "g059", "field": "insufficient_supporting_passage",
        "old": c.get("insufficient_supporting_passage"), "new": G059_ABSENCE,
        "citation": G059_ABSENCE,
        "reason": "Record the whole-corpus absence that justifies the negative label.",
    })
    if apply:
        c["question"] = G059_NEW_Q
        c["category"] = "unanswerable"
        c["answerability"] = "unanswerable"
        c["expected_evidence"] = G059_NEW_EV
        c["insufficient_supporting_passage"] = G059_ABSENCE
        c["expected_book"] = "book1"
        c["expected_page_ranges"] = [[462, 464]]
        c["evidence_pages_pdf"] = [463]
        c["reference_answer"] = (
            "Bishop derives K-means as the particular limit of EM for Gaussian mixtures "
            "in which the covariance matrices are constrained to epsilon*I and the "
            "responsibilities become hard 1-of-K assignments."
        )
        c["required_facts"] = []
        c["fact_anchors"] = []
        c["gold_chunk_ids"] = []
        c["gold_chunk_pos"] = []
        c["gold_chunk_status"] = "unanswerable"
        c["gold_chunk_reason"] = "R3 2026-10-07: cross-document claim unsupported by corpus"

    for entry in log:
        if apply:
            by[entry["case_id"]].setdefault("r3_correction", []).append(entry)

    if apply:
        DS.write_text(json.dumps(ds, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"APPLIED {len(log)} corrections to {DS.name}")
        print(f"backup at {BAK.name}")
    else:
        print(f"DRY RUN - {len(log)} corrections would be applied")

    print()
    for e in log:
        print(f"  {e['case_id']}.{e['field']}")
        print(f"    old: {str(e['old'])[:110]}")
        print(f"    new: {str(e['new'])[:110]}")
        print(f"    why: {e['reason'][:110]}")
        print()


if __name__ == "__main__":
    main()
