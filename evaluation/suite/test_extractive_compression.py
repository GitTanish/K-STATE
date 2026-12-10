"""Does extractive compression keep gold evidence? Zero API calls.

Size-matched: at each char budget, compare (a) rank truncation (top chunks by
fused rank until budget) vs (b) query-term-overlap selection. Metric: fraction
of gold facts with >=1 anchor chunk retained.

Run: .venv/Scripts/python.exe evaluation/suite/test_extractive_compression.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
POOL = 20
BUDGETS = [4000, 6000, 8000, 12000, 16000]
STOP = frozenset("the and for with are was were from that this what how why which does into about between their its can you your use used using".split())


def terms(text):
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in STOP}


def pick_rank(docs, budget):
    out, used = [], 0
    for i, d in enumerate(docs):
        n = len(d.page_content)
        if used + n > budget:
            break
        out.append(i)
        used += n
    return out


def pick_overlap(docs, query, budget):
    q = terms(query)
    scored = sorted(
        range(len(docs)),
        key=lambda i: (-len(q & terms(docs[i].page_content)), i),
    )
    out, used = [], 0
    for i in scored:
        n = len(docs[i].page_content)
        if used + n > budget:
            continue
        out.append(i)
        used += n
    return out


def main():
    from graph import hybrid_retriever, all_chunks
    from retrieval import get_doc_hash

    pos_by_hash = {get_doc_hash(d): i for i, d in enumerate(all_chunks)}
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    items = [q for q in data["questions"] if q["category"] != "unanswerable"]

    pools = []
    for it in items:
        docs = hybrid_retriever.hybrid_search(it["question"], k=POOL)[:POOL]
        positions = [pos_by_hash.get(get_doc_hash(d)) for d in docs]
        pools.append((it, docs, positions))

    def fact_cov(it, positions, keep):
        kept = {positions[i] for i in keep}
        facts = it.get("fact_anchors", [])
        if not facts:
            return None
        hit = sum(1 for f in facts if {a["chunk_position"] for a in f.get("anchors", [])} & kept)
        return hit / len(facts)

    print(f"pool={POOL}, cases={len(pools)}")
    print(f"{'budget':>7} {'rank_trunc':>11} {'overlap':>9} {'delta':>7}")
    rows = []
    for b in BUDGETS:
        r_cov, o_cov = [], []
        for it, docs, positions in pools:
            r = fact_cov(it, positions, pick_rank(docs, b))
            o = fact_cov(it, positions, pick_overlap(docs, it["question"], b))
            if r is not None:
                r_cov.append(r)
                o_cov.append(o)
        rm, om = sum(r_cov) / len(r_cov), sum(o_cov) / len(o_cov)
        print(f"{b:>7} {rm:>11.4f} {om:>9.4f} {om - rm:>+7.4f}")
        rows.append({"budget": b, "rank_truncation": round(rm, 4), "overlap": round(om, 4)})

    full = [fact_cov(it, pos, range(len(docs))) for it, docs, pos in pools]
    full = [x for x in full if x is not None]
    print(f"full pool ({POOL} chunks) ceiling: {sum(full) / len(full):.4f}")

    out = ROOT / "evaluation" / "results" / "extractive_compression_test.json"
    out.write_text(json.dumps({"pool": POOL, "rows": rows, "ceiling": round(sum(full) / len(full), 4)}, indent=1), encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()
