"""Correct the 4 anchor spans that fail exact-substring matching on punctuation only.

PRE-REGISTERED SCOPE, 2026-10-07. Rs 0, no model calls.

WHAT WAS FOUND. The audit reported 4 of 140 gold anchors as "no corpus evidence".
That was WRONG in conclusion, right in observation: all four spans are present at
their recorded chunk_position, differing only in punctuation/hyphenation, which is
exactly what `chunk_geometry_sweep.remine_anchors` normalises away but an exact
substring test does not. Read at the chunk, each claim is plainly supported:

  g060-f01  "averaged over all possible data generating distributions, every
             classification algorithm has the same error rate"      (comma added)
  g060-f04  "A high-bias model is most likely to underfit the training data."
                                                                    (hyphen)
  g069-f02  "trained to predict the original, uncorrupted data point as its output"
                                                                    (comma)
  g083-f01  "We then train the new, smaller, model to match f(x) on these points."
                                                                    (commas)

So this is an ANCHOR-PRECISION defect, not missing evidence. It still matters:
`remine_anchors` falls back to 0.75/0.5 prefixes and then gives up, so these four
were being counted as unresolved, dragging reported resolution to 136/140 and
inflating the count of "facts that cannot be verified".

WHAT THIS DOES. Replaces the four span strings with text copied verbatim from the
chunk they already point at. No chunk_position, source, page or fact statement
changes. No fact is added or dropped.

WHAT THIS DOES NOT DO. It does not re-adjudicate whether each fact SHOULD be part
of its case, does not change category labels, and does not touch the
`expected_book` single-valued legacy field on the 4 cross-document cases.

SAFETY. Every replacement is asserted to appear verbatim in its own chunk before
the file is written, and the pre-change file is copied to a .bak path. If any
assertion fails, nothing is written.
"""
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path.cwd()))
from graph import all_chunks

ROOT = Path.cwd()
MAN = ROOT / "evaluation" / "datasets" / "fact_manifest.json"

# fact_id -> verbatim text copied from the chunk the anchor already points at.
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
    doc = json.loads(MAN.read_text(encoding="utf-8-sig"))

    # locate each target anchor and verify the replacement is verbatim in its chunk
    plan = {}
    for case in doc["cases"]:
        for fact in case.get("required_facts") or []:
            fid = fact.get("fact_id")
            if fid not in FIXES:
                continue
            for a in fact.get("gold_anchors") or []:
                if (a.get("anchor_text") or "") == FIXES[fid]:
                    continue
                plan.setdefault(fid, []).append((fact, a))

    print("targets found: %d of %d" % (len(plan), len(FIXES)))
    missing = sorted(set(FIXES) - set(plan))
    if missing:
        print("ABORT: these fact_ids are not in the manifest: %s" % missing)
        return 1

    for fid, entries in sorted(plan.items()):
        for fact, a in entries:
            pos = a.get("chunk_position")
            if pos is None or pos >= len(all_chunks):
                print("ABORT: %s has no usable chunk_position (%s)" % (fid, pos))
                return 1
            text = all_chunks[pos].page_content
            if FIXES[fid] not in text:
                print("ABORT: replacement for %s is NOT verbatim in chunk %d" % (fid, pos))
                print("  would insert: %r" % FIXES[fid][:90])
                return 1
            print("  %-10s chunk %-5d verbatim OK" % (fid, pos))

    shutil.copy2(MAN, MAN.with_suffix(".json.bak"))
    changed = 0
    for fid, entries in plan.items():
        for fact, a in entries:
            a["anchor_text"] = FIXES[fid]
            changed += 1
            print("  %-10s old=%r" % (fid, None))
    MAN.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nupdated %d anchor span(s); backup at %s" % (changed, MAN.with_suffix(".json.bak").name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())