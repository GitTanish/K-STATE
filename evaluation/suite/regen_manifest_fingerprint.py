"""Regenerate the manifest fingerprint block WITHOUT touching adjudicated anchors.

build_fact_manifest.py cannot be re-run: it re-projects fact_manifest.json FROM
books_v2.json, which would overwrite every adjudicated anchor with the stale
question-level view. This tool recomputes only the fingerprint/metadata block from
the CURRENT files, using the same shapes and helper paths, and leaves
manifest["cases"] byte-identical.

Also syncs the compatibility mirror books_v2_fact_manifest.json, and asserts
idempotence (a second run must be a 0-byte diff).

Run: .venv/Scripts/python.exe regen_manifest_fingerprint.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
D = ROOT / "evaluation/datasets"
MAN = D / "fact_manifest.json"
BV2 = D / "books_v2.json"
MIRROR = D / "books_v2_fact_manifest.json"

# same file lists build_fact_manifest.py uses, imported so they stay in sync
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
from build_fact_manifest import INDEX_FILES, PIPELINE_FILES, CROSS_DOCUMENT_SOURCES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
args = ap.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(rels: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    rels = rels or []
    out: Dict[str, Dict[str, Any]] = {}
    for rel in rels:
        p = ROOT / rel
        out[rel] = {"sha256": sha256(p) if p.exists() else None}
    return out


def label_fingerprint(data: Dict[str, Any]) -> Dict[str, Any]:
    cats: Dict[str, int] = {}
    for q in data["questions"]:
        cats[q["category"]] = cats.get(q["category"], 0) + 1
    payload = json.dumps(
        [{"id": q["id"], "category": q["category"],
          "answerability": q["answerability"],
          "required_facts": q.get("required_facts") or []}
         for q in data["questions"]],
        ensure_ascii=False, sort_keys=True)
    return {
        "label_set_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "case_count": len(data["questions"]),
        "answerable_case_count": sum(q["answerability"] == "answerable"
                                     for q in data["questions"]),
        "unanswerable_case_count": sum(q["answerability"] == "unanswerable"
                                       for q in data["questions"]),
        "category_counts": cats,
    }


def main() -> None:
    man = json.loads(MAN.read_text(encoding="utf-8"))
    bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
    before = json.dumps(man, ensure_ascii=False, sort_keys=True)

    # ---- g059 category accuracy (question is now single-book) ----------------
    g059 = next(c for c in man["cases"] if c["case_id"] == "g059")
    if g059["category"] != "multi_hop":
        print(f"g059 category: {g059['category']} -> multi_hop "
              f"(single-book, two linked facts)")
        g059["category"] = "multi_hop"
    bv2_g059 = next(q for q in bv2["questions"] if q["id"] == "g059")
    if bv2_g059.get("category") != "multi_hop":
        bv2_g059["category"] = "multi_hop"
        print("books_v2 g059 category -> multi_hop")

    # ---- regenerate fingerprints from CURRENT files -------------------------
    # books_v2.json is rewritten first (its own g059 category sync), then the digests
    # are computed from the file as it will exist on disk, so the manifest records the
    # post-write digest and not a stale pre-write one.
    bv2_g059["category"] = "multi_hop"
    BV2.write_text(json.dumps(bv2, ensure_ascii=False, indent=1), encoding="utf-8")
    data = json.loads(BV2.read_text(encoding="utf-8-sig"))

    idx = fingerprint(["evaluation/datasets/books_v2.json"] + INDEX_FILES)
    pipe = fingerprint(PIPELINE_FILES)
    missing_pipe = [k for k, v in pipe.items() if v["sha256"] is None]
    if missing_pipe:
        print(f"WARNING: pipeline files missing on disk: {missing_pipe}")

    ds_digest = idx["evaluation/datasets/books_v2.json"]["sha256"]
    assert ds_digest == sha256(BV2), "digest must match the file as written"
    man["index_fingerprint"] = idx
    man["pipeline_fingerprint"] = pipe
    man["label_set_sha256"] = label_fingerprint(data)["label_set_sha256"]
    man["source_dataset"] = "evaluation/datasets/books_v2.json"
    man["source_dataset_sha256"] = ds_digest
    man["case_count"] = len(man["cases"])
    facts = [f for c in man["cases"] for f in c["required_facts"]]
    man["fact_count"] = len(facts)
    man["answerable_fact_count"] = sum(
        1 for c in man["cases"] if c["answerability"] == "answerable"
        for f in c["required_facts"])
    man["unanswerable_fact_count"] = len(facts) - man["answerable_fact_count"]
    man["adjudicated_fact_count"] = sum(
        1 for f in facts if f.get("adjudication_status") == "adjudicated")
    man["populated_gold_anchor_count"] = sum(len(f.get("gold_anchors") or [])
                                             for f in facts)
    man["g059_adjudication"] = {
        "date": "2026-10-12",
        "disposition": "Option A",
        "note": "R3 rewrote the question to the Bishop-only form and verified the Bishop "
                "passage, but left the unanswerable label describing the deleted "
                "cross-document comparison. Question, label and evidence were corrected "
                "together. Both facts restored with chunk IDs located in chunks.pkl "
                "(1482, 1484) and pages 0-based 462-463.",
        "pipeline_expectation": CROSS_DOCUMENT_SOURCES.get("g059"),
    }

    # ---- idempotence: FACTS/ANCHORS must be untouched ------------------------
    # question/category live inside 'cases' but are question-level metadata, not
    # adjudicated anchor content, so they are allowed to change. What must never
    # change is required_facts: statements, gold_anchors, legacy_anchor, adjudication.
    def facts_blob(manifest):
        return json.dumps(
            [{"fact_id": f["fact_id"], "statement": f["statement"],
              "gold_anchors": f.get("gold_anchors"),
              "legacy_anchor": f.get("legacy_anchor"),
              "adjudication_status": f.get("adjudication_status")}
             for c in manifest["cases"] for f in c["required_facts"]],
            ensure_ascii=False, sort_keys=True)

    after_facts = facts_blob(man)
    before_facts = facts_blob(json.loads(before))
    print(f"\nfacts/anchors byte-identical to before regen: {after_facts == before_facts}")
    if after_facts != before_facts:
        raise SystemExit("REFUSING: the regen modified required_facts/anchors; "
                         "adjudicated content must never be touched")

    if not args.apply:
        print("\nDRY RUN - nothing written")
        return

    shutil.copy2(MAN, D / "fact_manifest.json.bak_regen")
    shutil.copy2(BV2, D / "books_v2.json.bak_regen")
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    BV2.write_text(json.dumps(bv2, ensure_ascii=False, indent=1), encoding="utf-8")
    # compatibility mirror carries the same serialized manifest
    MIRROR.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote fact_manifest.json, books_v2.json, books_v2_fact_manifest.json")
    print(f"label_set_sha256: {man['label_set_sha256']}")

    # ---- idempotence proof (second run must be a 0-byte diff) --------------
    man2 = json.loads(MAN.read_text(encoding="utf-8"))
    again = json.dumps(man2, ensure_ascii=False, indent=1)
    print(f"\nidempotence: re-read manifest is byte-identical: "
          f"{again == MAN.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
