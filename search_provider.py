"""Tavily-like search abstraction over free DDG.

Tavily does in one API call what this module does in four steps:
  1. Search (DDG, free)
  2. Re-rank by relevance (query-term overlap + domain authority)
  3. Fetch + extract content (httpx + trafilatura)
  4. Score and filter results

The key insight: Tavily's value is not the search itself (DDG does that
for free) but the intelligence layer on top. This module adds that layer.

Usage:
    provider = DDGSearchProvider()
    results = await provider.search("What is backpropagation?")
    for r in results:
        print(f"{r.score:.2f} {r.title} {r.url}")
        print(f"  {r.content[:200]}...")
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional
from urllib.parse import urlparse

import httpx
from langchain_core.documents import Document

from config import config

logger = logging.getLogger("k_state.search")


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    score: float
    content: str = ""
    domain: str = ""
    metadata: dict = field(default_factory=dict)


_DOMAIN_AUTHORITY = {
    "arxiv.org": 1.5,
    "wikipedia.org": 1.4,
    "github.com": 1.3,
    "pytorch.org": 1.3,
    "tensorflow.org": 1.3,
    "scikit-learn.org": 1.3,
    "stanford.edu": 1.3,
    "mit.edu": 1.3,
    "berkeley.edu": 1.3,
    "deeplearning.ai": 1.2,
    "distill.pub": 1.4,
    "jmlr.org": 1.4,
    "papers.nips.cc": 1.4,
    "openai.com": 1.2,
    "anthropic.com": 1.2,
    "huggingface.co": 1.2,
    "medium.com": 0.9,
    "towardsdatascience.com": 0.8,
    "youtube.com": 0.3,
    "reddit.com": 0.4,
    "quora.com": 0.4,
    "facebook.com": 0.2,
    "twitter.com": 0.2,
    "x.com": 0.2,
}

_JUNK_DOMAINS = {
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "amazon.com",
    "ebay.com",
    "aliexpress.com",
    # Also scored as junk by evaluation/suite/search_provider_comparison.py.
    # They were listed in _DOMAIN_AUTHORITY without appearing here, so the
    # filter and the metric disagreed about the same domains.
    "reddit.com",
    "quora.com",
}

_QUERY_STOPWORDS = frozenset(
    "the and for with are was were from that this what how why which does into "
    "about between their its can you your use used using".split()
)

_DOMAIN_ACRONYMS = frozenset([
    "ai", "ml", "dl", "nlp", "cv", "rl", "gan", "vae", "cnn", "rnn",
    "lstm", "gru", "bert", "gpt", "llm", "sgd", "adam", "relu", "bn",
])


def _query_terms(query: str) -> set:
    terms = set()
    for t in re.findall(r"[a-z0-9]+", query.lower()):
        if t in _DOMAIN_ACRONYMS:
            terms.add(t)
        elif len(t) > 2 and t not in _QUERY_STOPWORDS:
            terms.add(t)
    return terms


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def _score_result(title: str, snippet: str, url: str, query: str) -> float:
    terms = _query_terms(query)
    if not terms:
        return 0.5

    title_hits = len(terms & set(re.findall(r"[a-z0-9]+", title.lower())))
    snippet_hits = len(terms & set(re.findall(r"[a-z0-9]+", snippet.lower())))
    title_weight = 2.0
    snippet_weight = 1.0
    raw = (title_hits * title_weight + snippet_hits * snippet_hits) / (len(terms) * (title_weight + snippet_weight))

    domain = _domain_of(url)
    authority = _DOMAIN_AUTHORITY.get(domain, 1.0)
    if domain in _JUNK_DOMAINS:
        authority = 0.1

    return min(1.0, raw * authority)


def _extract_content(text: str, query: str, char_cap: int) -> str:
    if not char_cap or len(text) <= char_cap:
        return text

    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 40]
    terms = _query_terms(query)
    if not paras or not terms:
        head = text[:char_cap]
        cut = max(head.rfind(". "), head.rfind("? "), head.rfind("! "), head.rfind("\n"))
        return head[: cut + 1].rstrip() if cut >= char_cap // 2 else head.rstrip()

    scores = [len(terms & set(re.findall(r"[a-z0-9]+", p.lower()))) for p in paras]
    ranked = sorted(range(len(paras)), key=lambda i: (-scores[i], i))
    chosen: List[tuple[int, str]] = []
    used = 0
    for i in ranked:
        if scores[i] == 0:
            break
        room = char_cap - used - len(chosen)
        if room < 80:
            break
        p = paras[i]
        if len(p) > room:
            p = p[:room]
            cut = max(p.rfind(". "), p.rfind("? "), p.rfind("! "), p.rfind("\n"))
            if cut >= room // 2:
                p = p[: cut + 1].rstrip()
            else:
                continue
        chosen.append((i, p))
        used += len(p)
    if not chosen:
        return text[:char_cap]
    return "\n".join(p for _, p in sorted(chosen))[:char_cap]


class DDGSearchProvider:
    """Tavily-like search provider backed by free DDG.

    Adds the intelligence layer Tavily provides:
    - Re-ranking by query-term overlap + domain authority
    - Domain filtering (junk domains deprioritized)
    - Relevance scoring per result
    - Smart content extraction (query-relevant passages, not head truncation)
    """

    def __init__(
        self,
        max_results: int = 5,
        fetch_top_pages: int = 3,
        page_chars: int = 1500,
        timeout_s: int = 10,
        over_fetch: int = 2,
    ):
        self.max_results = max_results
        self.fetch_top_pages = fetch_top_pages
        self.page_chars = page_chars
        self.timeout_s = timeout_s
        self.over_fetch = over_fetch
        self._semaphore = asyncio.Semaphore(3)

    async def search(self, query: str, timelimit: str = "") -> List[SearchResult]:
        from ddgs import DDGS

        raw = await self._ddg_search(query, timelimit)
        if not raw:
            return []

        scored = []
        for r in raw:
            title = r.get("title") or ""
            url = r.get("href") or r.get("link") or ""
            snippet = r.get("body") or r.get("snippet") or ""
            score = _score_result(title, snippet, url, query)
            scored.append((score, title, url, snippet))

        scored.sort(key=lambda x: -x[0])

        results: List[SearchResult] = []
        for score, title, url, snippet in scored[: self.max_results]:
            domain = _domain_of(url)
            results.append(SearchResult(
                title=title,
                url=url,
                snippet=snippet,
                score=score,
                domain=domain,
                metadata={"origin": "duckduckgo", "snippet": snippet},
            ))

        await self._enrich(results, query)
        return results

    async def _ddg_search(self, query: str, timelimit: str) -> List[dict]:
        def _run() -> List[dict]:
            with DDGS(timeout=self.timeout_s) as ddgs:
                return list(ddgs.text(
                    query,
                    region="wt-wt",
                    safesearch="moderate",
                    timelimit=timelimit or None,
                    max_results=self.max_results * self.over_fetch,
                    backend="auto",
                    timeout=self.timeout_s,
                ))

        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                asyncio.shield(loop.run_in_executor(None, _run)),
                timeout=self.timeout_s + 1,
            )
        except Exception:
            logger.warning("DDG search failed for: %s", query[:80], exc_info=True)
            return []

    async def _enrich(self, results: List[SearchResult], query: str) -> None:
        """Fetch and extract page bodies, keeping query-relevant passages.

        `query` MUST be the user's question. `_extract_content` ranks paragraphs
        by overlap with this argument, so passing the search snippet instead
        (the first draft did) selects passages by a summary of the page rather
        than by relevance to what was asked. Compare graph._fetch_page_text,
        which threads the real query through.
        """
        import trafilatura

        async def _fetch_one(r: SearchResult) -> None:
            if not r.url.startswith("http"):
                return
            if r.domain in _JUNK_DOMAINS:
                return
            async with self._semaphore:
                try:
                    async with httpx.AsyncClient(
                        timeout=self.timeout_s,
                        follow_redirects=True,
                        headers={"User-Agent": "K-STATE/1.0 (RAG research)"},
                    ) as client:
                        resp = await client.get(r.url)
                        resp.raise_for_status()
                    html = resp.text
                except Exception:
                    logger.debug("Fetch failed: %s", r.url)
                    return

            if trafilatura is not None:
                text = await asyncio.to_thread(
                    trafilatura.extract, html, include_comments=False, include_tables=False
                )
                extracted = (text or "").strip()
            else:
                extracted = re.sub(r"<[^>]+>", " ", html).strip()

            if extracted:
                r.content = _extract_content(extracted, query, self.page_chars)

        await asyncio.gather(*(_fetch_one(r) for r in results[: self.fetch_top_pages]))

    def to_documents(self, results: List[SearchResult]) -> List[Document]:
        docs = []
        for r in results:
            body = r.content or r.snippet
            docs.append(Document(
                page_content=f"[SOURCE: {r.title}]\nURL: {r.url}\n\n{body}",
                metadata={
                    "source": r.url,
                    "title": r.title,
                    "origin": "duckduckgo",
                    "score": r.score,
                    "domain": r.domain,
                    "snippet": r.snippet,
                },
            ))
        return docs


async def web_search_docs(query: str, timelimit: str = "") -> List[Document]:
    """Drop-in replacement for graph.web_search_docs with Tavily-like intelligence."""
    provider = DDGSearchProvider(
        max_results=config.web_max_results,
        fetch_top_pages=config.web_fetch_top_pages,
        page_chars=config.web_page_chars,
        timeout_s=config.web_timeout_s,
    )
    results = await provider.search(query, timelimit)
    return provider.to_documents(results)
