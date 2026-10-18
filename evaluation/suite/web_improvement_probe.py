"""Investigate web search improvement strategies.

Tests multiple query formulations and measures judged support on the 13 miss cases.
Uses the existing web recovery probe data as baseline.

Run: .venv/Scripts/python.exe evaluation/suite/web_improvement_probe.py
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
    ("g016", "What is the bias-variance decomposition in machine learning?",
     "bias-variance decomposition tradeoff error generalization"),
    ("g054", "How does the EM algorithm for GMMs work?",
     "EM algorithm Gaussian mixture model expectation maximization"),
    ("g058", "What is the MAP estimate for a Gaussian with known variance?",
     "MAP estimate Gaussian maximum a posteriori known variance"),
    ("g059", "Which of Geron's ensemble methods explicitly fits residuals?",
     "Geron ensemble methods fits residuals gradient boosting"),
    ("g060", "What is the ELBO in variational inference?",
     "ELBO evidence lower bound variational inference"),
    ("g062", "How does t-SNE work for dimensionality reduction?",
     "t-SNE t-distributed stochastic neighbor embedding dimensionality reduction"),
    ("g063", "What is the kernel trick in SVMs?",
     "kernel trick SVM support vector machine"),
    ("g065", "What are hard assignments in K-means?",
     "hard assignments K-means clustering"),
    ("g070", "What is the backpropagation algorithm?",
     "backpropagation algorithm gradient descent neural network"),
    ("g072", "Walk through Bishop's EM derivation",
     "Bishop EM derivation expectation maximization"),
    ("g073", "What is the difference between bagging and boosting?",
     "bagging boosting ensemble difference"),
    ("g076", "What is the attention mechanism in transformers?",
     "attention mechanism transformers self-attention"),
    ("g083", "What is the ReLU activation function?",
     "ReLU activation function rectified linear unit"),
]


def _query_terms(query: str) -> set:
    import re
    terms = set()
    for t in re.findall(r"[a-z0-9]+", query.lower()):
        if len(t) > 2 and t not in {"the", "and", "for", "with", "are", "was", "were", "from", "that", "this", "what", "how", "why", "which", "does", "into", "about", "between", "their", "its", "can", "you", "your", "use", "used", "using"}:
            terms.add(t)
    return terms


def _lexical_overlap(text: str, query: str) -> float:
    import re
    terms = _query_terms(query)
    if not terms:
        return 0.0
    text_terms = set(re.findall(r"[a-z0-9]+", text.lower()))
    return len(terms & text_terms) / len(terms)


async def _fetch_page_text(url: str, timeout: int = 10) -> str:
    import httpx
    import trafilatura
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = await client.get(url)
        resp.raise_for_status()
    html = resp.text
    text = await asyncio.to_thread(trafilatura.extract, html, include_comments=False, include_tables=False)
    return (text or "").strip()


async def _ddg_search(query: str, max_results: int = 5) -> list[dict]:
    from ddgs import DDGS
    def _run():
        with DDGS(timeout=10) as ddgs:
            return list(ddgs.text(query, max_results=max_results, region="wt-wt", safesearch="moderate"))
    loop = asyncio.get_running_loop()
    return await asyncio.wait_for(
        asyncio.shield(loop.run_in_executor(None, _run)),
        timeout=11,
    )


async def test_query_strategies():
    """Test different query formulations and measure lexical overlap."""
    print("=" * 70)
    print("Web Search Improvement Probe")
    print("=" * 70)
    print(f"  Cases: {len(MISS_CASES)} retrieval-miss cases")
    print()

    strategies = {
        "raw_question": lambda q, kw: q,
        "keywords": lambda q, kw: kw,
        "question + keywords": lambda q, kw: f"{q} {kw}",
        "natural_language": lambda q, kw: f"Explain {q.lower()} with examples",
        "academic": lambda q, kw: f"{kw} site:arxiv.org OR site:wikipedia.org",
        "textbook": lambda q, kw: f"{kw} textbook lecture notes",
    }

    results = {name: [] for name in strategies}

    for cid, question, keywords in MISS_CASES:
        print(f"  {cid}: {question[:60]}...")

        for strat_name, strat_fn in strategies.items():
            query = strat_fn(question, keywords)
            try:
                raw = await _ddg_search(query, max_results=5)
            except Exception as e:
                print(f"    {strat_name}: search failed ({e})")
                continue

            if not raw:
                results[strat_name].append({"case_id": cid, "overlap": 0.0, "n_results": 0})
                continue

            best_overlap = 0.0
            best_url = ""
            for r in raw:
                title = r.get("title", "")
                snippet = r.get("body", "")
                text = f"{title} {snippet}"
                overlap = _lexical_overlap(text, question)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_url = r.get("href", "")

            if best_url.startswith("http") and best_overlap > 0.3:
                try:
                    page_text = await _fetch_page_text(best_url)
                    page_overlap = _lexical_overlap(page_text[:5000], question)
                    best_overlap = max(best_overlap, page_overlap)
                except Exception:
                    pass

            results[strat_name].append({
                "case_id": cid,
                "overlap": round(best_overlap, 3),
                "n_results": len(raw),
            })

            print(f"    {strat_name}: overlap={best_overlap:.3f}, results={len(raw)}")

            await asyncio.sleep(1)

    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  {'Strategy':<25} {'Avg Overlap':>12} {'Total Cases':>12}")
    for strat_name, rows in results.items():
        if rows:
            avg = sum(r["overlap"] for r in rows) / len(rows)
            print(f"  {strat_name:<25} {avg:>12.3f} {len(rows):>12}")

    output = ROOT / "evaluation" / "results" / "web_improvement_probe.json"
    output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\n  Wrote {output}")
    return results


def main():
    asyncio.run(test_query_strategies())


if __name__ == "__main__":
    main()
