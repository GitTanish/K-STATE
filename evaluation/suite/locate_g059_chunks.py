"""Resolve real chunk_id + chunk_position for the two g059 anchors.

The schema REQUIRES both fields. The spans cross a page boundary, so I look for the
chunk in chunks.pkl whose text contains each anchor, and record which page that chunk
actually covers. Where no single chunk holds the span, record the chunk holding the
anchor's first page and note the merge explicitly rather than inventing an ID.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from source_search import _norm

import graph as G

chunks = G.all_chunks
vs = G.vector_store
id_by_pos = {int(p): d for p, d in vs.index_to_docstore_id.items()}
pos_by_id = {v: k for k, v in id_by_pos.items()}

SPANS = [
    ("g059-f01", "book1",
     "we can derive the K-means algorithm as a particular limit of EM for Gaussian mixtures"),
    ("g059-f02", "book1",
     "Thus, in this limit, we obtain a hard assignment of data points to clusters, just as "
     "in the K-means algorithm, so that γ(znk) →rnk where rnk is defined by (9.2)."),
]


def nrm(s):
    return " ".join(_norm(s).split()).lower()


print("=" * 100)
print("LOCATING THE g059 ANCHOR CHUNKS IN chunks.pkl")
print("=" * 100)
for fid, book, span in SPANS:
    n = nrm(span)
    exact, partial = [], []
    for i, d in enumerate(chunks):
        if book not in str(d.metadata.get("source", "")):
            continue
        t = nrm(d.page_content)
        if n in t:
            exact.append(i)
        else:
            # first 60 normalised chars present?
            if n[:60] in t:
                partial.append(i)
    print(f"\n{fid}")
    print(f"   exact single-chunk matches : {exact[:5]}")
    print(f"   partial (first-60) matches : {partial[:5]}")
    if exact:
        i = exact[0]
        m = chunks[i].metadata
        did = id_by_pos.get(i)
        print(f"   using chunk {i}: chunk_id={did}, "
              f"chunk_position={i}, meta page={m.get('page')} (0-based)")
    elif partial:
        i = partial[0]
        m = chunks[i].metadata
        did = id_by_pos.get(i)
        print(f"   no exact single chunk; first-partial chunk {i}: chunk_id={did}, "
              f"chunk_position={i}, meta page={m.get('page')} (0-based)")
    else:
        print("   NOT FOUND in any chunk")
