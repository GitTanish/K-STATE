"""Layer 1 - Retrieval quality benchmark (OFFLINE, no LLM calls).

Metrics : Recall@{1,3,5,10}, MRR@10, NDCG@5, Precision@5
Relevance judge:
  STRONG hit : retrieved chunk text contains the dataset's verbatim
               expected_evidence snippet (normalized for PDF artifacts)
  WEAK hit   : chunk from expected_book AND within expected_page_ranges
Run:  python evaluation/suite/retrieval_metrics.py [--k 10]
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v1.json"


def normalize(text: str) -> str:
    """Normalize for PDF-extraction noise: ligatures, hyphen linebreaks, spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*", "", text)      # de-hyphenate line breaks
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)    # collapse punctuation
    return re.sub(r"\s+", " ", text).strip()


def squash(text: str) -> str:
    """Space-insensitive form: survives PDF damage that fuses words together
    ('evidence lower bound' extracted as 'evidencelowerbound')."""
    return re.sub(r"\s+", "", normalize(text))


def load_relevant_sets():
    """question -> (book, pages:set[int], evidence_norm:str)"""
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    out = []
    for q in data["questions"]:
        pages = set()
        raw_ranges = q.get("expected_page_ranges") or []
        if isinstance(raw_ranges, str):
            raw_ranges = json.loads(raw_ranges)
        for lo, hi in raw_ranges:
            pages.update(range(int(lo), int(hi) + 1))
        out.append({
            "id": q["id"],
            "question": q["question"],
            "book": q["expected_book"],
            "pages": pages,
            "evidence": normalize(q.get("expected_evidence", "")),
            "difficulty": q.get("difficulty", "?"),
        })
    return out


def judge(doc, item):
    """Return 'strong' | 'weak' | None."""
    src = Path(str(doc.metadata.get("source", ""))).stem.lower()
    try:
        page = int(doc.metadata.get("page", -1)) + 1  # loader pages are 0-based
    except (TypeError, ValueError):
        page = -1
    content_n = normalize(doc.page_content)

    if item["evidence"] and len(item["evidence"]) > 25 and item["evidence"] in content_n:
        return "strong"
    if item["book"].lower() in src and page in item["pages"]:
        return "weak"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    from graph import hybrid_retriever, all_chunks

    items = load_relevant_sets()

    # --- Ground-truth calibration -------------------------------------------
    # Dataset page labels are PRINTED book numbers; PDF indices differ by a
    # drifting front-matter offset. Locate each evidence snippet's REAL PDF
    # page(s) once, then judge against ground truth instead of labels.
    print("Calibrating ground truth against corpus...", flush=True)
    chunks_n = [(d, squash(d.page_content)) for d in all_chunks]
    scored, excluded = [], []
    for item in items:
        needle = squash(item["evidence"])[:100]
        actual_pages = {
            int(d.metadata.get("page", -1)) + 1
            for d, c in chunks_n if needle and len(needle) > 25 and needle in c
        }
        src_books = {Path(str(d.metadata.get("source", ""))).stem.lower()
                     for d, c in chunks_n if needle and len(needle) > 25 and needle in c}
        if not actual_pages or not item["evidence"]:
            excluded.append((item["id"], "evidence text not extractable in corpus"))
            continue
        item["actual_pages"] = actual_pages
        item["actual_book"] = (src_books.pop() if len(src_books) == 1 else item["book"]).lower()
        item["needle_squash"] = squash(item["evidence"])[:120]
        scored.append(item)

    print(f"Scorable: {len(scored)}  |  excluded (extraction damage): {len(excluded)}")
    for qid, why in excluded:
        print(f"   - {qid}: {why}")
    print("=" * 56)

    def judge(doc, item):
        """'strong' if evidence present (space-insensitive); 'weak' if same book/page vicinity."""
        if item["needle_squash"] in squash(doc.page_content):
            return "strong"
        src = Path(str(doc.metadata.get("source", ""))).stem.lower()
        try:
            page = int(doc.metadata.get("page", -1)) + 1
        except (TypeError, ValueError):
            return None
        near = any(abs(page - p) <= 1 for p in item["actual_pages"])
        if item["actual_book"] in src and near:
            return "weak"
        return None

    K = args.k
    hits_at = {k: 0 for k in (1, 3, 5, 10)}
    rr_sum, ndcg_sum, p5_sum, n = 0, 0, 0, 0
    strong_total = 0
    by_difficulty = {}

    import math

    for item in scored:
        docs = hybrid_retriever.hybrid_search(item["question"], k=K)[:K]
        judged = [judge(d, item) for d in docs]
        first_strong = next((i for i, j in enumerate(judged) if j == "strong"), None)
        first_any = next((i for i, j in enumerate(judged) if j), None)

        for k in hits_at:
            if first_any is not None and first_any < k:
                hits_at[k] += 1
        if first_any is not None:
            rr_sum += 1.0 / (first_any + 1)
        if first_strong is not None:
            strong_total += 1
            rels = [1 if j else 0 for j in judged[:5]]
            dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
            idcg = sum(1 / math.log2(i + 2) for i in range(min(5, sum(rels))))
            ndcg_sum += dcg / idcg if idcg else 0.0
        p5_sum += sum(1 for j in judged[:5] if j) / 5.0
        n += 1

        d = item["difficulty"]
        stat = by_difficulty.setdefault(d, {"n": 0, "hit5": 0})
        stat["n"] += 1
        if first_any is not None and first_any < 5:
            stat["hit5"] += 1

    print(f"Retrieval quality over {n} scorable questions (hybrid RRF, k={K})")
    print("=" * 56)
    for k in sorted(hits_at):
        print(f"  Recall@{k:<3} {hits_at[k]/n:.1%}   ({hits_at[k]}/{n})")
    print(f"  MRR@10     {rr_sum/n:.3f}")
    print(f"  NDCG@5     {ndcg_sum/n:.3f}")
    print(f"  Precision@5 {p5_sum/n:.3f}")
    print(f"  Strong-evidence hit rate: {strong_total/n:.1%}")
    print("-" * 56)
    for d, s in sorted(by_difficulty.items()):
        print(f"  {d:<8} Recall@5 = {s['hit5']}/{s['n']} ({s['hit5']/s['n']:.0%})")


if __name__ == "__main__":
    main()
