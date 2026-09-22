"""Retriever-leg ablation: dense-only vs sparse-only (BM25) vs RRF-fused.

Light-RAG-style leaderboard over the calibrated books_v1 ground truth.
Zero LLM calls - isolates retrieval quality from generator variance entirely.

Arms:
    dense  : FAISS similarity_search_with_score
    sparse : BM25Okapi lexical scoring
    fused  : HybridRetriever.hybrid_search (production RRF)

Metrics : MRR@10, Recall@{1,3,5,8,10}, Precision@5, strong-evidence hit rate.
Slicing : per-archetype MRR (hand-labeled primary archetype per question).
Hypotheses (checked programmatically every run):
    H1 exact-term: BM25 holds within 2pts MRR of dense on named-entity queries
    H2 paraphrase: dense strictly beats BM25 on concept-paraphrase queries
    H3 fusion safety: recall@10(fused) >= best single leg - 2pts
    H4 blend floor: MRR(fused) >= worst single leg - 1pt

Run: python evaluation/suite/retriever_ablation.py
Out : evaluation/results/retriever_ablation_<ts>.json + retriever_ablation_latest.md
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import retrieval_metrics as rm  # calibrated ground truth + judging primitives

ARCHETYPES = {
    "q001": "numeric_formula", "q002": "numeric_formula", "q003": "exact_term",
    "q004": "procedural", "q005": "numeric_formula", "q006": "numeric_formula",
    "q007": "exact_term", "q008": "exact_term", "q009": "numeric_formula",
    "q010": "numeric_formula", "q011": "exact_term", "q012": "numeric_formula",
    "q013": "exact_term", "q014": "concept_paraphrase", "q015": "procedural",
    "q016": "concept_paraphrase", "q017": "concept_paraphrase",
    "q018": "exact_term", "q019": "comparative", "q020": "comparative",
    "q021": "comparative", "q022": "concept_paraphrase", "q023": "concept_paraphrase",
    "q024": "concept_paraphrase", "q025": "concept_paraphrase",
    "q026": "concept_paraphrase", "q027": "exact_term", "q028": "exact_term",
    "q029": "concept_paraphrase", "q030": "concept_paraphrase",
    "q031": "concept_paraphrase", "q032": "exact_term", "q033": "exact_term",
    "q034": "comparative", "q035": "procedural", "q036": "numeric_formula",
    "q037": "comparative", "q038": "comparative", "q039": "procedural",
    "q040": "procedural", "q041": "exact_term", "q042": "comparative",
    "q043": "procedural", "q044": "comparative", "q045": "comparative",
    "q046": "procedural", "q047": "procedural", "q048": "procedural",
    "q049": "exact_term", "q050": "exact_term",
}

K = 10


def calibrate(items, chunks):
    """Locate each evidence snippet's real PDF pages (printed-label drift fix)."""
    chunks_sq = [(d, rm.squash(d.page_content)) for d in chunks]
    scored, excluded = [], []
    for item in items:
        needle = rm.squash(item["evidence"])[:100]
        pages, books = set(), set()
        for d, c in chunks_sq:
            if needle and len(needle) > 25 and needle in c:
                pages.add(int(d.metadata.get("page", -1)) + 1)
                books.add(Path(str(d.metadata.get("source", ""))).stem.lower())
        if not pages or not item["evidence"]:
            excluded.append(item["id"])
            continue
        item["actual_pages"] = pages
        item["actual_book"] = books.pop() if len(books) == 1 else item["book"].lower()
        item["needle"] = rm.squash(item["evidence"])[:120]
        item["archetype"] = ARCHETYPES.get(item["id"], "uncategorized")
        scored.append(item)
    return scored, excluded


def judge(doc, item):
    if item["needle"] in rm.squash(doc.page_content):
        return "strong"
    src = Path(str(doc.metadata.get("source", ""))).stem.lower()
    try:
        page = int(doc.metadata.get("page", -1)) + 1
    except (TypeError, ValueError):
        return None
    if item["actual_book"] in src and any(abs(page - p) <= 1 for p in item["actual_pages"]):
        return "weak"
    return None


def run_arm(name, searcher, scored):
    per_q = {}
    for item in scored:
        docs = searcher(item["question"], k=K)[:K]
        judged = [judge(d, item) for d in docs]
        first_any = next((i for i, j in enumerate(judged) if j), None)
        per_q[item["id"]] = {
            "archetype": item["archetype"],
            "first_rank": first_any,
            "rr": (1.0 / (first_any + 1)) if first_any is not None else 0.0,
            "recalls": {k: (1 if first_any is not None and first_any < k else 0) for k in (1, 3, 5, 8, 10)},
            "p5": sum(1 for j in judged[:5] if j) / 5.0,
            "strong": 1 if "strong" in judged else 0,
        }
    n = len(per_q)
    agg = {
        "mrr": sum(q["rr"] for q in per_q.values()) / n,
        "recalls": {k: sum(q["recalls"][k] for q in per_q.values()) / n for k in (1, 3, 5, 8, 10)},
        "precision@5": sum(q["p5"] for q in per_q.values()) / n,
        "strong_hit": sum(q["strong"] for q in per_q.values()) / n,
    }
    return {"name": name, "aggregate": agg, "per_question": per_q}


def main():
    from graph import hybrid_retriever, all_chunks

    items = rm.load_relevant_sets()
    scored, excluded = calibrate(items, all_chunks)
    print(f"Scorable: {len(scored)}  |  excluded (extraction damage): {len(excluded)}")

    def dense_s(q, k):
        return [d for d, _ in hybrid_retriever.vector_store.similarity_search_with_score(q, k=k)]

    def sparse_s(q, k):
        return hybrid_retriever.sparse_search(q, k=k)

    def fused_s(q, k):
        return hybrid_retriever.hybrid_search(q, k=k)

    arms = {}
    for name, fn in (("dense", dense_s), ("sparse", sparse_s), ("fused", fused_s)):
        t0 = time.perf_counter()
        arms[name] = run_arm(name, fn, scored)
        print(f"{name:>6}: MRR {arms[name]['aggregate']['mrr']:.3f}  ({time.perf_counter()-t0:.1f}s)")

    # ---- per-archetype MRR ----
    archetypes = sorted({i["archetype"] for i in scored})
    arch_mrr = {a: {} for a in archetypes}
    for a in archetypes:
        ids = [i["id"] for i in scored if i["archetype"] == a]
        for name in arms:
            arch_mrr[a][name] = sum(arms[name]["per_question"][q]["rr"] for q in ids) / len(ids)

    # ---- hypothesis verification ----
    def mrr_on(arm, archetype):
        ids = [i["id"] for i in scored if i["archetype"] == archetype]
        return sum(arms[arm]["per_question"][q]["rr"] for q in ids) / len(ids)

    exact_ids = [i["id"] for i in scored if i["archetype"] == "exact_term"]
    para_ids = [i["id"] for i in scored if i["archetype"] == "concept_paraphrase"]
    h = {}
    if exact_ids:
        s, d = mrr_on("sparse", "exact_term"), mrr_on("dense", "exact_term")
        h["H1_exact_term_sparse_wins"] = {
            "claim": "MRR(sparse) >= MRR(dense) - 0.02 on exact-term queries",
            "value": f"{s:.3f} vs {d:.3f}", "verdict": "PASS" if s >= d - 0.02 else "FAIL",
        }
    if para_ids:
        s, d = mrr_on("sparse", "concept_paraphrase"), mrr_on("dense", "concept_paraphrase")
        h["H2_paraphrase_dense_wins"] = {
            "claim": "MRR(dense) > MRR(sparse) on concept-paraphrase queries",
            "value": f"{d:.3f} vs {s:.3f}", "verdict": "PASS" if d > s else "FAIL",
        }
    r = {n: arms[n]["aggregate"]["recalls"][10] for n in arms}
    h["H3_fusion_never_loses_recall"] = {
        "claim": "recall@10(fused) >= best single leg - 0.02",
        "value": f"fused {r['fused']:.3f} vs best leg {max(r['dense'], r['sparse']):.3f}",
        "verdict": "PASS" if r["fused"] >= max(r["dense"], r["sparse"]) - 0.02 else "FAIL",
    }
    m = {n: arms[n]["aggregate"]["mrr"] for n in arms}
    h["H4_fusion_safe_blend"] = {
        "claim": "MRR(fused) >= worst single leg - 0.01",
        "value": f"fused {m['fused']:.3f} vs worst leg {min(m['dense'], m['sparse']):.3f}",
        "verdict": "PASS" if m["fused"] >= min(m["dense"], m["sparse"]) - 0.01 else "FAIL",
    }

    # ---- report ----
    ts = datetime.now(timezone.utc)
    lines = [
        "# Retriever-Leg Ablation - dense vs BM25 vs RRF (books_v1, calibrated)",
        "",
        f"Scorable questions: {len(scored)} | k={K} | zero LLM calls",
        f"Run: {ts.isoformat()}",
        "",
        "## Leaderboard",
        "",
        "| metric | dense only | sparse (BM25) | RRF fused |",
        "|---|---:|---:|---:|",
    ]
    a = {n: arms[n]["aggregate"] for n in arms}
    lines.append(f"| **MRR@10** | {a['dense']['mrr']:.3f} | {a['sparse']['mrr']:.3f} | {a['fused']['mrr']:.3f} |")
    for k in (1, 3, 5, 8, 10):
        lines.append(f"| recall@{k} | {a['dense']['recalls'][k]:.3f} | {a['sparse']['recalls'][k]:.3f} | {a['fused']['recalls'][k]:.3f} |")
    lines.append(f"| precision@5 | {a['dense']['precision@5']:.3f} | {a['sparse']['precision@5']:.3f} | {a['fused']['precision@5']:.3f} |")
    lines.append(f"| strong-evidence hit | {a['dense']['strong_hit']:.3f} | {a['sparse']['strong_hit']:.3f} | {a['fused']['strong_hit']:.3f} |")

    lines += ["", "## MRR by query archetype", "",
              "| archetype | n | dense | sparse | fused |", "|---|---:|---:|---:|---:|"]
    for arch in archetypes:
        n_a = sum(1 for i in scored if i["archetype"] == arch)
        v = arch_mrr[arch]
        lines.append(f"| {arch} | {n_a} | {v['dense']:.3f} | {v['sparse']:.3f} | {v['fused']:.3f} |")

    lines += ["", "## Hypothesis verification", "", "| hypothesis | claim | value | verdict |", "|---|---|---|---|"]
    for key, hyp in h.items():
        lines.append(f"| `{key}` | {hyp['claim']} | {hyp['value']} | **{hyp['verdict']}** |")

    report = "\n".join(lines) + "\n"
    results_dir = ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "retriever_ablation_latest.md").write_text(report, encoding="utf-8")
    stamp = ts.strftime("%Y-%m-%d_%H%M%S")
    (results_dir / f"retriever_ablation_{stamp}.json").write_text(
        json.dumps({
            "timestamp": ts.isoformat(), "k": K, "scorable": len(scored), "excluded": excluded,
            "archetype_map": ARCHETYPES,
            "arms": {n: {"aggregate": arms[n]["aggregate"]} for n in arms},
            "archetype_mrr": arch_mrr, "hypotheses": h,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n" + report)
    print(f"Saved: retriever_ablation_latest.md + retriever_ablation_{stamp}.json")


if __name__ == "__main__":
    main()
