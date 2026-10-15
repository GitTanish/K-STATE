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


def nrm(s):
    return " ".join(_norm(s).split()).lower()


# Which chunks carry book1 around page 462/463?
near = [(i, d.metadata.get("page"), d.metadata.get("page_end"))
        for i, d in enumerate(chunks)
        if "book1" in str(d.metadata.get("source", ""))
        and d.metadata.get("page") in (461, 462, 463)
        and d.metadata.get("page_end") in (462, 463, 464)]
print("book1 chunks with page in 461-463 / page_end 462-464:")
for i, p1, p2 in near:
    print(f"   chunk {i}: page={p1}..{p2} chunk_id={id_by_pos.get(i)}")

print()
print("What does the 'particular limit of EM' sentence look like in chunks?")
for i, p1, p2 in near:
    t = nrm(chunks[i].page_content)
    j = t.find("particular limit of em")
    if j >= 0:
        print(f"   chunk {i} (p{p1}-{p2}): ...{t[max(0,j-90):j+140]}...")
    j2 = t.find("derive the k-means")
    if j2 >= 0:
        print(f"   chunk {i} (p{p1}-{p2}) [derive]: ...{t[max(0,j2-90):j2+140]}...")
print()
# search every book1 chunk for the opening words
print("Any book1 chunk with 'k-means algorithm as a particular limit':")
for i, d in enumerate(chunks):
    if "book1" not in str(d.metadata.get("source", "")):
        continue
    t = nrm(d.page_content)
    if "particular limit of em" in t:
        m = d.metadata
        print(f"   chunk {i} page={m.get('page')}-{m.get('page_end')} chunk_id={id_by_pos.get(i)}")
        j = t.find("particular limit of em")
        print(f"      ...{t[max(0,j-120):j+120]}...")
