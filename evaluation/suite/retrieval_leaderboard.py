"""Retrieval-leg leaderboard: dense vs BM25 vs RRF vs the shipped hybrid.

Zero LLM calls. Population: books_v2 answerable questions carrying >=1
gold_chunk_ids (the only retrieval-scorable predicate). All arms run at k=10.

The shipped graph's retrieval leg is hybrid_search verbatim (graph.py:804) - the
query-type classification it also performs does not alter the returned docs, so
the shipped column is labelled as identical to the RRF leg rather than faked as
a separate number.

Metrics are fact-level (dev convention, cf. retrieval_metrics_k12.json): recall@k
= mean per-question fraction of gold chunks retrieved in top-k; MRR@10 = mean
reciprocal rank of the first gold chunk; P@1 = top-1 is a gold chunk; hit@5 =
question-level any-gold-in-top-5. Denominators printed for every rate.

A second "weak same-book" predicate block mirrors retrieval_metrics_v2.py:72
exactly (question-level first hit where the doc's source stem contains
expected_book) so the high-percentage family is measured per arm alongside the
honest chunk-grounded family, not instead of it.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

K = 10
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUT = ROOT / "evaluation" / "results" / f"retrieval_leaderboard_{datetime.now(timezone.utc).date()}.json"


def main() -> None:
    from books_claim_benchmark import build_chunk_id_map
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    data = DATASET.read_bytes()
    qs = json.loads(data.decode("utf-8-sig"))["questions"]
    answerable = [q for q in qs if q["answerability"] == "answerable"]
    scored = [q for q in answerable if q.get("gold_chunk_ids")]
    no_gold = [q["id"] for q in answerable if not q.get("gold_chunk_ids")]

    hash_to_uuid = {h: str(u) for h, u in build_chunk_id_map().items()}
    universe = set(hash_to_uuid.values())

    missing = [q["id"] for q in scored
               if any(str(g) not in universe for g in q["gold_chunk_ids"])]
    if missing:
        scored = [q for q in scored if q["id"] not in missing]
        print(f"EXCLUDED {len(missing)} question(s) with un-mappable gold ids: {missing}")

    arms = {
        "dense": lambda q: hybrid_retriever.dense_search(q, k=K),
        "sparse": lambda q: hybrid_retriever.sparse_search(q, k=K),
        "rrf": lambda q: hybrid_retriever.hybrid_search(q, k=K),
        "shipped": lambda q: hybrid_retriever.hybrid_search(q, k=K),
    }

    def squash(s: str) -> str:
        return re.sub(r"\s+", " ", s or "").lower()

    weak_pop = [q for q in answerable if q.get("expected_book")]

    per_case, agg = {}, {a: {} for a in arms}
    for arm, fn in arms.items():
        recalls = {r: [] for r in (1, 3, 5, 8, 10)}
        rrs, p1, hit5 = [], [], []
        weak_hits = {r: 0 for r in (1, 3, 5, 10)}
        weak_rr = 0.0
        for q in scored:
            gold = {str(g) for g in q["gold_chunk_ids"]}
            ids = [hash_to_uuid.get(get_doc_hash(d)) for d in fn(q["question"])]
            ids = [i for i in ids if i]
            ranks = [r for r, i in enumerate(ids, start=1) if i in gold]
            for r, acc in recalls.items():
                acc.append(len([x for x in ranks if x <= r]) / len(gold))
            rrs.append(1.0 / ranks[0] if ranks else 0.0)
            p1.append(1.0 if ranks and ranks[0] == 1 else 0.0)
            hit5.append(1.0 if any(r <= 5 for r in ranks) else 0.0)
            per_case.setdefault(q["id"], {})[arm] = {"ranks": ranks, "n_gold": len(gold)}
        for q in weak_pop:
            first_any = None
            for i, d in enumerate(fn(q["question"])):
                if q["expected_book"] in Path(str(d.metadata.get("source", ""))).stem.lower():
                    first_any = i
                    break
            for r in weak_hits:
                if first_any is not None and first_any < r:
                    weak_hits[r] += 1
            if first_any is not None:
                weak_rr += 1.0 / (first_any + 1)
        n, nw = len(scored), len(weak_pop)
        agg[arm] = {
            "n": n,
            "mrr@10": round(sum(rrs) / n, 4),
            **{f"recall@{r}": round(sum(v) / n, 4) for r, v in recalls.items()},
            "p@1": round(sum(p1) / n, 4),
            "hit@5": round(sum(hit5) / n, 4),
            "weak": {
                "n": nw,
                **{f"recall@{r}": round(weak_hits[r] / nw, 4) for r in weak_hits},
                "mrr@10": round(weak_rr / nw, 4),
            },
        }
        w = agg[arm]["weak"]
        print(f"  {arm:8s} n={n} " + "  ".join(f"{k}={v:.3f}" for k, v in agg[arm].items()
                                               if k not in ("n", "weak")))
        print(f"  {arm:8s} weak n={nw} recall@1={w['recall@1']:.3f} recall@3={w['recall@3']:.3f} "
              f"mrr@10={w['mrr@10']:.3f}")

    # coherence check: shipped == rrf by construction here; do not present them as
    # independent measurements.
    assert agg["shipped"] == agg["rrf"], "shipped leg diverged from hybrid_search"
    (agg["shipped"],) = [{**agg["shipped"], "identical_to": "rrf"}]

    payload = {
        "created": datetime.now(timezone.utc).isoformat(),
        "k": K,
        "dataset": str(DATASET),
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "population": {
            "predicate": "books_v2 answerable AND has >=1 gold_chunk_ids",
            "n_scored": len(scored),
            "n_answerable": len(answerable),
            "excluded_no_gold": no_gold,
            "index_chunks": len(universe),
            "weak_predicate": "question-level first doc whose source stem contains "
                              "expected_book (mirrors retrieval_metrics_v2.py:72)",
        },
        "notes": [
            "zero LLM calls; deterministic local retrieval only",
            "fact-level recall@k = mean per-question fraction of gold chunks in top-k",
            "shipped retrieval leg is hybrid_search verbatim (graph.py:804); query-type "
            "classification does not alter docs, so no separate shipped number exists",
            "KSTATE_SPLADE was not enabled for this run",
            "retrieval-leg metrics do not predict answer quality at the measured "
            "resolution (EVALUATION.md 8.14-8.20, 8.34)",
        ],
        "aggregates": agg,
        "per_case": per_case,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"denominator: {len(scored)} scored questions; excluded (no gold): {len(no_gold)}")


if __name__ == "__main__":
    main()
