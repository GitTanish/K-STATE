import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}

text = CTX["contexts"]["g074"]["text"]
chunks = text.split("\n\n")
print(f"g074 gate context: {len(chunks)} chunks, {len(text)} chars")
print()

HEAD = "Regularization is any modification we make"
SPAN = "any modification we make to a learning algorithm that is intended to reduce its generalization error but not its training error"
TAIL = "reduce its generalization error but not its training error"


def find(sub):
    hits = []
    for i, c in enumerate(chunks):
        if sub in c:
            hits.append((i, c.find(sub)))
    return hits


print(f"HEAD  {HEAD!r}")
print(f"   in chunks: {find(HEAD)}")
print(f"SPAN  {SPAN[:60]!r}...")
print(f"   in chunks: {find(SPAN)}")
print(f"TAIL  {TAIL!r}")
print(f"   in chunks: {find(TAIL)}")
print()
print("stitched-text checks (what s8.41 actually tested):")
joined = " ".join(text.split())
print(f"   SPAN in stitched text : {SPAN in joined}")
print(f"   HEAD in stitched text : {HEAD in joined}")
print()

# which chunks hold the pieces, and are they adjacent?
hc = [i for i, _ in find(HEAD)]
sc = [i for i, _ in find(TAIL)]
print(f"head chunk(s): {hc}   tail chunk(s): {sc}")
if hc and sc:
    print(f"adjacent? {min(sc) - max(hc) in (1, 0)}")
    for i in sorted(set(hc) | set(sc)):
        c = chunks[i]
        print(f"\n--- chunk {i} ({len(c)} chars) first 300:")
        print("   " + c[:300].replace("\n", " "))
        print(f"--- chunk {i} last 200:")
        print("   " + c[-200:].replace("\n", " "))
print()

# how many manifest anchors span a chunk boundary?
print("=" * 90)
print("BOUNDARY-SPLIT ANCHORS: present stitched, absent from every single chunk")
print("=" * 90)


def boundary_split(cid):
    t = CTX["contexts"][cid]["text"]
    ch = [c for c in t.split("\n\n")]
    out = []
    for f in mf.get(cid, []):
        for a in (f.get("gold_anchors") or []):
            s = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(s) < 15:
                continue
            stitched = s in " ".join(t.split())
            per_chunk = any(s in c for c in ch)
            if stitched and not per_chunk:
                out.append(f["fact_id"])
    return out


tot = split = 0
cases_split = {}
for cid in CTX["contexts"]:
    b = boundary_split(cid)
    n = sum(1 for f in mf.get(cid, []) for _ in (f.get("gold_anchors") or []))
    tot += n
    split += len(b)
    if b:
        cases_split[cid] = b
print(f"anchors total: {tot} | present-in-stitched but split across chunks: "
      f"{len(cases_split)} anchor(s) in {len(cases_split)} case(s) -> {cases_split}")
print()
print(">> The s8.41 VERBATIM class was computed on stitched text, so it certifies the")
print("   SPAN. The reading unit is the chunk. g074-f03 is the case where they differ.")
