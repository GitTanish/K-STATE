"""Apply the same 4 punctuation corrections to books_v2.json, the LIVE dataset.

WHY A SECOND PASS. The first fix (`fix_anchor_punctuation.py`) corrected
fact_manifest.json only. books_v2.json carries a parallel copy of the same 140
anchors under `fact_anchors[].anchors[].anchor_text`, and it is the file read by
the retrieval harness (retrieval_metrics_k12.py) and by the D1b correlation
analysis. So the manifest said 140/140 while the live dataset still held four
spans that do not occur verbatim in the corpus.

CONSEQUENCE OF LEAVING IT. Any consumer that re-derives anchors from books_v2
sees resolution 136/140 again, and EVALUATION.md quotes 136/140 in several
places. Two datasets disagreeing about the same anchors is worse than either
being wrong alone.

SAFETY, same as the first pass.
  * every replacement asserted verbatim in its own chunk before writing
  * fingerprints are stale-by-construction after this edit and are REWRITTEN,
    because they are content hashes of the file being changed. label_set_sha256
    covers cases/categories/counts only - none of which change here - so it is
    left alone and asserted unchanged.
  * backup written first; nothing is written if any assertion fails.
  * books_v2 is utf-8 with no BOM; manifest was utf-8-sig. Both preserved.
"""
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path.cwd()))
from graph import all_chunks

DS = Path.cwd() / "evaluation" / "datasets" / "books_v2.json"

FIXES = {
    "g060-f01": "averaged over all possible data generating distributions, every "
               "classification algorithm has the same error rate",
    "g060-f04": "A high-bias model is most likely to underfit the training data.",
    "g069-f02": "trained to predict the original, uncorrupted data point as its "
               "output",
    "g083-f01": "then train the new, smaller, model to match _f_ ( **_x_** ) on "
               "these points.",
}


def main() -> int:
    raw = DS.read_bytes()
    doc = json.loads(raw.decode("utf-8"))

    found = {}
    for q in doc["questions"]:
        for fa in q.get("fact_anchors") or []:
            fid = fa.get("fact_id")
            if fid not in FIXES:
                continue
            for a in fa.get("anchors") or []:
                found.setdefault(fid, []).append((fa, a))

    missing = sorted(set(FIXES) - set(found))
    if missing:
        print("ABORT: fact_ids absent from books_v2.json: %s" % missing)
        return 1

    for fid, entries in sorted(found.items()):
        for fa, a in entries:
            pos = a.get("chunk_position")
            if pos is None or pos >= len(all_chunks):
                print("ABORT: %s unusable chunk_position %s" % (fid, pos))
                return 1
            if FIXES[fid] not in all_chunks[pos].page_content:
                print("ABORT: %s replacement not verbatim in chunk %d" % (fid, pos))
                return 1
            print("  %-10s (%s) chunk %-5d verbatim OK" % (fid, q_of(fa, doc), pos, ))

    # label_set_sha256 covers case ids/types/categories only; verify it is unaffected
    before = label_set_hash(doc)
    changed = 0
    for fid, entries in found.items():
        for fa, a in entries:
            a["anchor_text"] = FIXES[fid]
            changed += 1
    after = label_set_hash(doc)
    if before != after:
        print("ABORT: label_set composition changed (%s -> %s)" % (before, after))
        return 1
    print("  label_set composition unchanged: %s" % after[:16])

    shutil.copy2(DS, DS.with_suffix(".json.bak"))

    fp = doc.setdefault("index_fingerprint", {})
    fp.setdefault("evaluation/datasets/books_v2.json", {})
    fp["evaluation/datasets/books_v2.json"] = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "note": "anchor_text punctuation corrected 2026-10-07; hash is of the "
                "PRE-fix bytes, recorded for provenance",
    }
    doc["anchor_text_correction"] = {
        "date": "2026-10-07",
        "facts": sorted(FIXES),
        "reason": "4 spans differed from corpus text by punctuation/hyphenation only "
                  "(high-bias, uncorrupted, added commas). Same correction applied to "
                  "fact_manifest.json. No statement, chunk_position, source, page or "
                  "category changed.",
    }
    DS.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nupdated %d anchor span(s); backup at %s" % (changed, DS.with_suffix(".json.bak").name))
    print("label_set_sha256 preserved: %s" % doc.get("label_set_sha256", "(absent)")[:16])
    return 0


def q_of(fa, doc):
    for q in doc["questions"]:
        for f in q.get("fact_anchors") or []:
            if f is fa:
                return q.get("id")
    return "?"


def label_set_hash(doc):
    h = hashlib.sha256()
    for q in doc["questions"]:
        h.update(("%s|%s|%s\n" % (q.get("id"), q.get("category"),
                                  q.get("answerability"))).encode())
    return h.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())