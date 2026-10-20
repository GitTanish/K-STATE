"""Apply the R3 corrections to fact_manifest.json too.

The judge (atomic_fact_judge.load_labels) reads fact_manifest.json, NOT
books_v2.json. The R3 corrections were applied to books_v2.json only, so the
first full re-judge silently used the OLD fact set for g055 (2 facts, not 3) and
the OLD category for g059. This makes the two files agree.

Also updates g059 to unanswerable and refreshes the affected fingerprint fields.

Run: .venv/Scripts/python.exe evaluation/suite/apply_r3_manifest.py --apply
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
BAK = ROOT / "evaluation" / "datasets" / "fact_manifest.json.bak_r3"

G055_F3 = {
    "fact_id": "g055-f03",
    "statement": (
        "Geron permits flipping when the class is preserved: assuming the "
        "mushrooms are symmetrical, you can also flip the pictures horizontally"
    ),
    "gold_anchors": [{
        "source": "book3",
        "page": 330,
        # 2026-10-18: was the md5 content-hash of the chunk text; the schema
        # requires the docstore UUID (repaired repo-wide for g055).
        "chunk_id": "d1ebac6c-0091-42be-9c22-b68e9b7d8402",
        "chunk_position": 6018,
        "role": "positive",
        "anchor_text": (
            "Assuming the mushrooms are symmetrical, you can also flip the "
            "pictures horizontally."
        ),
    }],
}

G059_ABSENCE = (
    "Whole-corpus check 2026-10-07: 'k-means' appears on 20 pages of book1 and 1 page "
    "of book3 (an introduction bullet listing); 'centroid' and 'cluster mean' appear on "
    "0 pages of book3. Geron's book does not substantively cover K-means."
)


def main() -> None:
    apply = "--apply" in sys.argv
    man = json.loads(MAN.read_text(encoding="utf-8"))
    by = {c["case_id"]: c for c in man["cases"]}

    if not apply:
        print("DRY RUN — pass --apply")
    else:
        shutil.copy2(MAN, BAK)
        print("backup ->", BAK.name)

    # ---- g055: add the third fact + anchor, retype the case ---------------
    c = by["g055"]
    print("g055 before:", c.get("case_type"), "| facts:", len(c["required_facts"]))
    if apply:
        c["case_type"] = "cross_document"
        ids = {f["fact_id"] for f in c["required_facts"]}
        if G055_F3["fact_id"] not in ids:
            c["required_facts"].append(G055_F3)
        c.setdefault("r3_correction", []).append({
            "field": "required_facts / case_type",
            "old": "conceptual_synthesis, 2 facts (both book2)",
            "new": "cross_document, 3 facts (book2 + book3)",
            "citation": "book3 PDF p331 'Data Augmentation'",
            "reason": "Question asked where Goodfellow and Geron agree; the Geron "
                      "half was unanchored and the two books differ in emphasis.",
        })
    print("g055 after: ", c.get("case_type"), "| facts:", len(c["required_facts"]))

    # ---- g059: retype unanswerable, drop its facts -----------------------
    c = by["g059"]
    print("g059 before:", c.get("case_type"), c.get("answerability"),
          "| facts:", len(c.get("required_facts", [])))
    if apply:
        c["case_type"] = "unanswerable"
        c["answerability"] = "unanswerable"
        c["insufficient_supporting_passage"] = G059_ABSENCE
        c["required_facts"] = []
        c.setdefault("r3_correction", []).append({
            "field": "answerability / required_facts",
            "old": "cross_document, answerable, 2 facts",
            "new": "unanswerable, 0 facts",
            "citation": G059_ABSENCE,
            "reason": "The Geron comparison the question asks for is not answerable "
                      "from this corpus (0 centroid mentions in book3).",
        })
    print("g059 after: ", c.get("case_type"), c.get("answerability"),
          "| facts:", len(c.get("required_facts", [])))

    # ---- refresh the derived counts --------------------------------------
    if apply:
        cases = man["cases"]
        facts = [f for c in cases for f in c.get("required_facts", [])]
        ans_facts = [f for c in cases if c.get("answerability") == "answerable"
                     for f in c.get("required_facts", [])]
        una_facts = [f for c in cases if c.get("answerability") == "unanswerable"
                     for f in c.get("required_facts", [])]
        man["case_count"] = len(cases)
        man["fact_count"] = len(facts)
        man["answerable_fact_count"] = len(ans_facts)
        man["unanswerable_fact_count"] = len(una_facts)
        man["populated_gold_anchor_count"] = sum(
            len(f.get("gold_anchors", [])) for f in facts
        )
        MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print()
        print(f"case_count {man['case_count']} | fact_count {man['fact_count']} "
              f"(answerable {man['answerable_fact_count']}, "
              f"unanswerable {man['unanswerable_fact_count']})")
        print("NOTE: label_set_sha256 / index_fingerprint are now stale by design - "
              "they describe the pre-correction label set. They must be regenerated "
              "with the project's own tooling before this is treated as canonical.")


if __name__ == "__main__":
    main()
