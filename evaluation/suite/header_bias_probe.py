"""Header-dilution diagnostic - is the [book | section: .. | pp.] prefix why 8 facts
are unreachable?

Runs entirely on the local bge-small-en-v1.5 embedder (config.embedding_model,
loaded by graph.py via HuggingFaceEmbeddings with normalize_embeddings=True).
No API calls, no re-embedding of the corpus, no FAISS rebuild. ~30 local
embeddings.

WHY THIS IS THE RIGHT FIRST TEST
Re-embedding all 6,721 chunks would change dense geometry corpus-wide and
invalidate every existing index artifact, on an unverified hypothesis. The
hypothesis is cheap to test directly: embed the specific gold chunks with and
without the header prefix and compare the query similarity.

METHOD NOTE - two corrections to the sketched snippet:
1. Import path. Production uses langchain_huggingface.HuggingFaceEmbeddings, not
   langchain_community.embeddings.HuggingFaceBgeEmbeddings. Using a different
   wrapper risks a different pooling/normalisation convention than the index was
   built with, which would make the comparison meaningless.
2. Passage vs query encoding. bge models are asymmetric: queries get the
   instruction prefix and documents do not. The correct call is
   embed_documents() for chunks and embed_query() for the question. Using
   embed_query() for both (as sketched) systematically penalises the passage.
3. bge-small-en-v1.5 uses CLS pooling + L2 normalisation, so dot product IS
   cosine similarity. The numbers are directly comparable to FAISS scores.

INTERPRETATION
  delta > +0.05 sustained  -> header is diluting the body vector; re-embedding
                               the corpus with clean body text is justified.
  delta ~ 0 or negative    -> the embedder is not suppressed; the chunk text
                               itself lacks overlap with the question, so the
                               cause is elsewhere (section-boundary cuts, tiny
                               fragments) and re-embedding would waste the work.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"

# The 8 facts with ZERO anchors retrieved at production depth k=60, plus the
# two partially-retrieved ones for contrast.
UNREACHABLE = [
    "g016-f02", "g062-f01", "g062-f03", "g063-f02",
    "g070-f01", "g083-f01", "g083-f02",
]
PARTIAL = ["g073-f03", "g060-f02"]
# Control: facts that ARE retrieved. If the header hurt these too, the header
# is not the differentiator.
CONTROL = ["g003-f01", "g010-f01", "g072-f01"]

HDR_RE = re.compile(r"^\[book\d+\s*\|\s*section:.*?\]\s*", re.S)


def strip_header(text: str) -> str:
    return HDR_RE.sub("", text, count=1).strip()


def main() -> int:
    import numpy as np
    from graph import embeddings          # production embedder, same instance
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    questions = {c["id"]: c["question"] for c in ds["questions"]}
    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            # Must be a list comprehension. Appending a generator expression
            # stores a one-shot generator, so the first consumer exhausts it and
            # every later lookup sees an empty list - which silently reduced the
            # whole probe to zero targets.
            gold.setdefault(g["fact_id"], []).extend(
                [a["chunk_id"] for a in (g.get("anchors") or [])])
    docstore, _ = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict

    # Collect the target chunks per case, and confirm each is genuinely absent
    # from the top 60 so the diagnosis is about recall, not ranking.
    targets: dict[str, list] = {}
    presence: dict[str, dict] = {}
    cases = sorted({f.split("-")[0] for f in UNREACHABLE + PARTIAL + CONTROL})
    for cid in cases:
        docs = hybrid_retriever.hybrid_search(questions[cid], k=60)
        rank_of = {get_doc_hash(d): i for i, d in enumerate(docs, start=1)}
        chunks = []
        for fid in UNREACHABLE + PARTIAL + CONTROL:
            if not fid.startswith(cid + "-"):
                continue
            uuids = [u for u in gold.get(fid, []) if u in by_uuid]
            ranks = [rank_of.get(get_doc_hash(by_uuid[u])) for u in uuids]
            presence[fid] = {"n_anchors": len(uuids),
                             "ranks": ranks,
                             "in_top60": sum(1 for r in ranks if r is not None)}
            for u in uuids:
                if u not in chunks:
                    chunks.append(u)
        targets[cid] = chunks

    print("HEADER-DILUTION DIAGNOSTIC")
    print("  embedder: %s (local, normalize_embeddings=True)"
          % getattr(embeddings, "model_name", "HuggingFaceEmbeddings"))
    print("  dot product == cosine (CLS pooling + L2 norm)\n")

    rows = []
    for cid in cases:
        try:
            uuids = targets[cid]
        except KeyError:
            print("  %-6s SKIPPED: no target chunks collected" % cid)
            continue
        if not uuids:
            print("  %-6s SKIPPED: 0 anchor chunks resolved" % cid)
            continue
        raw = [by_uuid[u].page_content for u in uuids]
        body = [strip_header(t) for t in raw]
        q_vec = np.asarray(embeddings.embed_query(questions[cid]), dtype=np.float32)
        with_h = np.asarray(embeddings.embed_documents(raw), dtype=np.float32)
        without = np.asarray(embeddings.embed_documents(body), dtype=np.float32)
        sim_h = with_h @ q_vec
        sim_b = without @ q_vec
        delta = sim_b - sim_h

        print("  %s  (%d anchor chunk(s))" % (cid, len(uuids)))
        print("      header chars stripped: %d mean (%.1f%% of chunk)"
              % (sum(len(a) - len(b) for a, b in zip(raw, body)),
                 100 * sum(len(a) - len(b) for a, b in zip(raw, body)) / sum(len(a) for a in raw)))
        for i, u in enumerate(uuids):
            print("      sim with header %.4f -> body-only %.4f   delta %+.4f"
                  % (sim_h[i], sim_b[i], delta[i]))
        for i, u in enumerate(uuids):
            for fid, meta in presence.items():
                if u in gold.get(fid, []):
                    rows.append({"case_id": cid, "fact_id": fid,
                                 "in_top60": meta["in_top60"],
                                 "n_anchors": meta["n_anchors"],
                                 "sim_with_header": round(float(sim_h[i]), 4),
                                 "sim_body_only": round(float(sim_b[i]), 4),
                                 "delta": round(float(delta[i]), 4)})
        print("      mean delta %+.4f" % delta.mean())
        print()

    unreach = [r for r in rows if r["in_top60"] == 0]
    other = [r for r in rows if r["in_top60"] > 0]
    print("=" * 70)
    print("VERDICT")
    print("=" * 70)
    if unreach:
        mu = sum(r["delta"] for r in unreach) / len(unreach)
        print("  unreachable anchors (n=%d)  mean delta %+.4f" % (len(unreach), mu))
    if other:
        mo = sum(r["delta"] for r in other) / len(other)
        print("  retrieved anchors   (n=%d) mean delta %+.4f" % (len(other), mo))
    if unreach:
        mu = sum(r["delta"] for r in unreach) / len(unreach)
        if mu > 0.05:
            print("\n  HEADER DILUTION CONFIRMED (delta > +0.05). Re-embedding the")
            print("  corpus with body-only text is justified.")
        elif mu > 0:
            print("\n  Weak positive (delta %+.4f, below +0.05). Not enough on its own." % mu)
        else:
            print("\n  HYPOTHESIS REFUTED (delta %+.4f <= 0). The embedder is NOT" % mu)
            print("  suppressed by the header. Re-embedding 6,721 chunks would change")
            print("  corpus geometry for zero gain. Look at section-boundary cuts and")
            print("  the 401 sub-300-char fragments instead.")

    (RESULTS / "header_bias_probe_2026-10-03.json").write_text(
        json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print("\nwrote header_bias_probe_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
