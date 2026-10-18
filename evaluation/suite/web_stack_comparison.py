"""Head-to-head: FlashRank vs term-overlap, Crawl4AI vs trafilatura, SearXNG vs DDG.

Uses the 13 retrieval-miss cases from the web recovery probe (§8.6).
Tests each component in isolation, then the combined pipeline.

Run: .venv/Scripts/python.exe evaluation/suite/web_stack_comparison.py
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

TEST_URLS = [
    "https://en.wikipedia.org/wiki/Backpropagation",
    "https://en.wikipedia.org/wiki/K-means_clustering",
    "https://en.wikipedia.org/wiki/Attention_(machine_learning)",
    "https://distill.pub/2016/augmented-rnns/",
    "https://arxiv.org/abs/1706.03762",
]


def test_flashrank_vs_termoverlap():
    """Test 1: Does FlashRank beat term-overlap for relevance scoring?"""
    from flashrank import Ranker, RerankRequest

    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=".cache/flashrank")

    print("=" * 70)
    print("TEST 1: FlashRank vs Term-Overlap (13 miss cases)")
    print("=" * 70)

    import re

    wins_flash = 0
    wins_term = 0
    ties = 0

    for cid, query in MISS_CASES:
        from ddgs import DDGS
        with DDGS(timeout=10) as ddgs:
            raw = list(ddgs.text(query, max_results=5, region="wt-wt", safesearch="moderate"))

        if not raw:
            continue

        candidates = []
        for i, r in enumerate(raw):
            title = r.get("title") or ""
            url = r.get("href") or r.get("link") or ""
            snippet = r.get("body") or r.get("snippet") or ""
            candidates.append({"title": title, "url": url, "snippet": snippet, "idx": i})

        request = RerankRequest(query=query, passages=[
            {"id": str(c["idx"]), "title": c["title"], "text": c["snippet"]}
            for c in candidates
        ])
        response = ranker.rank(request)
        flash_order = [int(p["id"]) for p in response]

        terms = set()
        for t in re.findall(r"[a-z0-9]+", query.lower()):
            if len(t) > 2:
                terms.add(t)
        term_scores = []
        for c in candidates:
            text = (c["title"] + " " + c["snippet"]).lower()
            hits = sum(1 for t in terms if t in text)
            term_scores.append(hits)
        term_order = sorted(range(len(candidates)), key=lambda i: -term_scores[i])

        flash_top = flash_order[0] if flash_order else -1
        term_top = term_order[0] if term_order else -1

        if flash_top == term_top:
            ties += 1
        else:
            flash_score = 1.0 / (flash_order.index(0) + 1) if 0 in flash_order else 0
            term_score = 1.0 / (term_order.index(0) + 1) if 0 in term_order else 0
            if flash_score > term_score:
                wins_flash += 1
            else:
                wins_term += 1

        print(f"  {cid}: flash_top={flash_top} term_top={term_top} "
              f"{'TIE' if flash_top == term_top else 'FLASH' if flash_score > term_score else 'TERM'}")

    print(f"\n  FlashRank wins: {wins_flash}, Term-overlap wins: {wins_term}, Ties: {ties}")
    return {"flash_wins": wins_flash, "term_wins": wins_term, "ties": ties}


async def _fetch_html(url: str) -> str:
    import httpx
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
    async with httpx.AsyncClient(timeout=10, follow_redirects=True, headers=headers) as client:
        resp = await client.get(url)
        return resp.text


async def _crawl4ai_extract(url: str) -> str:
    from crawl4ai import AsyncWebCrawler
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url)
        return result.markdown if result else ""


def test_crawl4ai_vs_trafilatura():
    """Test 2: Does Crawl4AI beat trafilatura on ML textbook pages?"""
    print()
    print("=" * 70)
    print("TEST 2: Crawl4AI vs Trafilatura (5 ML pages)")
    print("=" * 70)

    import trafilatura

    results = []
    for url in TEST_URLS:
        print(f"\n  {url}")

        t0 = time.monotonic()
        try:
            html = asyncio.run(_fetch_html(url))
        except Exception as e:
            print(f"    Fetch failed: {e}")
            continue
        t_fetch = time.monotonic() - t0

        t0 = time.monotonic()
        traf_text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
        t_traf = time.monotonic() - t0

        t0 = time.monotonic()
        try:
            crawl_text = asyncio.run(_crawl4ai_extract(url))
        except Exception as e:
            crawl_text = ""
            print(f"    Crawl4AI failed: {e}")
        t_crawl = time.monotonic() - t0

        traf_len = len(traf_text)
        crawl_len = len(crawl_text)
        winner = "CRAWL4AI" if crawl_len > traf_len * 1.1 else "TRAFILATURA" if traf_len > crawl_len * 1.1 else "TIE"

        print(f"    Fetch: {t_fetch:.2f}s")
        print(f"    Trafilatura: {traf_len} chars in {t_traf:.2f}s")
        print(f"    Crawl4AI:    {crawl_len} chars in {t_crawl:.2f}s")
        print(f"    Winner: {winner}")

        results.append({
            "url": url,
            "trafilatura_chars": traf_len,
            "crawl4ai_chars": crawl_len,
            "trafilatura_time_s": round(t_traf, 2),
            "crawl4ai_time_s": round(t_crawl, 2),
            "winner": winner,
        })

    return results


def test_searxng_vs_ddg():
    """Test 3: Does SearXNG surface better results than DDG for ML queries?"""
    print()
    print("=" * 70)
    print("TEST 3: SearXNG vs DDG (13 miss cases)")
    print("=" * 70)

    import httpx

    SEARXNG_URL = "http://localhost:8080"

    try:
        r = httpx.get(f"{SEARXNG_URL}/search", params={"q": "test", "format": "json"}, timeout=3)
        if r.status_code != 200:
            print(f"  SearXNG not available at {SEARXNG_URL} (status {r.status_code})")
            return None
    except Exception:
        print(f"  SearXNG not available at {SEARXNG_URL}")
        return None

    from ddgs import DDGS

    wins_searx = 0
    wins_ddg = 0
    ties = 0

    for cid, query in MISS_CASES:
        with DDGS(timeout=10) as ddgs:
            ddg_results = list(ddgs.text(query, max_results=5, region="wt-wt", safesearch="moderate"))

        try:
            r = httpx.get(f"{SEARXNG_URL}/search", params={"q": query, "format": "json"}, timeout=10)
            searx_results = r.json().get("results", [])
        except Exception:
            searx_results = []

        ddg_titles = [r.get("title", "") for r in ddg_results]
        searx_titles = [r.get("title", "") for r in searx_results]

        ddg_has_relevant = any(any(t in title.lower() for t in ["machine learning", "neural", "algorithm", "model", "training"]) for title in ddg_titles)
        searx_has_relevant = any(any(t in title.lower() for t in ["machine learning", "neural", "algorithm", "model", "training"]) for title in searx_titles)

        if ddg_has_relevant and searx_has_relevant:
            ties += 1
        elif searx_has_relevant:
            wins_searx += 1
        elif ddg_has_relevant:
            wins_ddg += 1
        else:
            ties += 1

        print(f"  {cid}: DDG={len(ddg_results)} results, SearXNG={len(searx_results)} results, "
              f"DDG_relevant={ddg_has_relevant}, SearX_relevant={searx_has_relevant}")

    print(f"\n  SearXNG wins: {wins_searx}, DDG wins: {wins_ddg}, Ties: {ties}")
    return {"searx_wins": wins_searx, "ddg_wins": wins_ddg, "ties": ties}


def test_combined_pipeline():
    """Test 4: Combined pipeline (DDG + FlashRank + Crawl4AI) latency."""
    print()
    print("=" * 70)
    print("TEST 4: Combined pipeline latency (3 cases)")
    print("=" * 70)

    from ddgs import DDGS
    from flashrank import Ranker, RerankRequest

    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=".cache/flashrank")

    latencies = []
    for cid, query in MISS_CASES[:3]:
        t0 = time.monotonic()

        with DDGS(timeout=10) as ddgs:
            raw = list(ddgs.text(query, max_results=5, region="wt-wt", safesearch="moderate"))

        request = RerankRequest(query=query, passages=[
            {"id": str(i), "title": r.get("title", ""), "text": r.get("body", "")}
            for i, r in enumerate(raw)
        ])
        response = ranker.rank(request)
        top_idx = int(response[0]["id"]) if response else 0

        if raw and top_idx < len(raw):
            url = raw[top_idx].get("href") or raw[top_idx].get("link") or ""
            if url.startswith("http"):
                try:
                    from crawl4ai import AsyncWebCrawler
                    async def _crawl():
                        async with AsyncWebCrawler() as crawler:
                            result = await crawler.arun(url=url)
                            return result.markdown if result else ""
                    asyncio.run(_crawl())
                except Exception:
                    pass

        elapsed = time.monotonic() - t0
        latencies.append(elapsed)
        print(f"  {cid}: {elapsed:.2f}s (DDG + FlashRank + Crawl4AI)")

    avg = sum(latencies) / len(latencies) if latencies else 0
    print(f"\n  Average latency: {avg:.2f}s")
    return {"latencies": latencies, "average_s": round(avg, 2)}


def main():
    results = {}

    try:
        results["flashrank_vs_termoverlap"] = test_flashrank_vs_termoverlap()
    except Exception as e:
        print(f"  FlashRank test failed: {e}")
        results["flashrank_vs_termoverlap"] = {"error": str(e)}

    try:
        results["crawl4ai_vs_trafilatura"] = test_crawl4ai_vs_trafilatura()
    except Exception as e:
        print(f"  Crawl4AI test failed: {e}")
        results["crawl4ai_vs_trafilatura"] = {"error": str(e)}

    try:
        results["searxng_vs_ddg"] = test_searxng_vs_ddg()
    except Exception as e:
        print(f"  SearXNG test failed: {e}")
        results["searxng_vs_ddg"] = {"error": str(e)}

    try:
        results["combined_pipeline"] = test_combined_pipeline()
    except Exception as e:
        print(f"  Combined pipeline test failed: {e}")
        results["combined_pipeline"] = {"error": str(e)}

    output = ROOT / "evaluation" / "results" / "web_stack_comparison.json"
    output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\n  Wrote {output}")


if __name__ == "__main__":
    main()
