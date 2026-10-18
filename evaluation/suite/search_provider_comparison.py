"""Head-to-head: current DDG pipeline vs Tavily-like abstraction.

Uses the 13 retrieval-miss cases from the web recovery probe (§8.6).
Compares:
  1. Current pipeline (graph.web_search_docs)
  2. New abstraction (search_provider.DDGSearchProvider)

Metrics:
  - Result relevance (score distribution)
  - Domain quality (junk vs authoritative)
  - Content coverage (chars extracted)
  - Latency

Run: .venv/Scripts/python.exe evaluation/suite/search_provider_comparison.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MISS_CASES = [
    ("g016", "What is the bias-variance decomposition in machine learning?"),
    ("g054", "How does the EM algorithm for GMMs work?"),
    ("g058", "What is the MAP estimate for a Gaussian with known variance?"),
    ("g059", "Which of Geron's ensemble methods explicitly fits residuals?"),
    ("g060", "What is the ELBO in variational inference?"),
    ("g062", "How does t-SNE work for dimensionality reduction?"),
    ("g063", "What is the kernel trick in SVMs?"),
    ("g065", "What are hard assignments in K-means?"),
    ("g070", "What is the backpropagation algorithm?"),
    ("g072", "Walk through Bishop's EM derivation"),
    ("g073", "What is the difference between bagging and boosting?"),
    ("g076", "What is the attention mechanism in transformers?"),
    ("g083", "What is the ReLU activation function?"),
]


async def main() -> None:
    from graph import web_search_docs as current_search
    from search_provider import DDGSearchProvider

    provider = DDGSearchProvider(max_results=5, fetch_top_pages=3, page_chars=1500)

    print("Head-to-head: Current DDG vs Tavily-like abstraction")
    print("=" * 70)
    print(f"  Cases: {len(MISS_CASES)} retrieval-miss cases from §8.6")
    print()

    current_results = []
    new_results = []

    for cid, query in MISS_CASES:
        print(f"  {cid}: {query[:60]}...")

        t0 = time.monotonic()
        current_docs = await current_search(query)
        t_current = time.monotonic() - t0

        t0 = time.monotonic()
        new_search_results = await provider.search(query)
        new_docs = provider.to_documents(new_search_results)
        t_new = time.monotonic() - t0

        current_results.append({
            "case_id": cid,
            "query": query,
            "n_docs": len(current_docs),
            "total_chars": sum(len(d.page_content) for d in current_docs),
            "latency_s": round(t_current, 2),
            "domains": [str(d.metadata.get("source", "")).split("/")[2] if "/" in str(d.metadata.get("source", "")) else "?" for d in current_docs],
        })

        new_results.append({
            "case_id": cid,
            "query": query,
            "n_docs": len(new_docs),
            "total_chars": sum(len(d.page_content) for d in new_docs),
            "latency_s": round(t_new, 2),
            "domains": [r.domain for r in new_search_results],
            "scores": [round(r.score, 3) for r in new_search_results],
            "has_content": [bool(r.content) for r in new_search_results],
        })

        await asyncio.sleep(2.5)

    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)

    cur_total_chars = sum(r["total_chars"] for r in current_results)
    new_total_chars = sum(r["total_chars"] for r in new_results)
    cur_total_latency = sum(r["latency_s"] for r in current_results)
    new_total_latency = sum(r["latency_s"] for r in new_results)

    print(f"  {'Metric':<30} {'Current':>12} {'New':>12} {'Delta':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'Total chars extracted':<30} {cur_total_chars:>12} {new_total_chars:>12} {new_total_chars - cur_total_chars:>+12}")
    print(f"  {'Total latency (s)':<30} {cur_total_latency:>12.1f} {new_total_latency:>12.1f} {new_total_latency - cur_total_latency:>+12.1f}")
    print(f"  {'Avg docs per case':<30} {sum(r['n_docs'] for r in current_results)/len(current_results):>12.1f} {sum(r['n_docs'] for r in new_results)/len(new_results):>12.1f}")

    print()
    print("  Domain quality:")
    cur_domains = [d for r in current_results for d in r["domains"]]
    new_domains = [d for r in new_results for d in r["domains"]]
    cur_junk = sum(1 for d in cur_domains if any(j in d for j in ["youtube", "facebook", "reddit", "quora"]))
    new_junk = sum(1 for d in new_domains if any(j in d for j in ["youtube", "facebook", "reddit", "quora"]))
    print(f"    Current: {cur_junk}/{len(cur_domains)} junk domains")
    print(f"    New:     {new_junk}/{len(new_domains)} junk domains")

    print()
    print("  Score distribution (new abstraction):")
    all_scores = [s for r in new_results for s in r["scores"]]
    if all_scores:
        print(f"    Min:    {min(all_scores):.3f}")
        print(f"    Max:    {max(all_scores):.3f}")
        print(f"    Mean:   {sum(all_scores)/len(all_scores):.3f}")
        print(f"    Scores: {all_scores}")

    print()
    print("  Content coverage (new abstraction):")
    for r in new_results:
        content_count = sum(1 for h in r["has_content"] if h)
        print(f"    {r['case_id']}: {content_count}/{len(r['has_content'])} pages with content, scores={r['scores']}")

    output = ROOT / "evaluation" / "results" / "search_provider_comparison.json"
    output.write_text(json.dumps({
        "current": current_results,
        "new": new_results,
        "summary": {
            "current_total_chars": cur_total_chars,
            "new_total_chars": new_total_chars,
            "current_total_latency_s": round(cur_total_latency, 1),
            "new_total_latency_s": round(new_total_latency, 1),
            "current_junk_domains": cur_junk,
            "new_junk_domains": new_junk,
        },
    }, indent=1), encoding="utf-8")
    print(f"\n  Wrote {output}")


if __name__ == "__main__":
    asyncio.run(main())
