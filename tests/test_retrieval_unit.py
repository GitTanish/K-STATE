import os
import pickle
import re
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock
import pytest
import asyncio
from langchain_core.documents import Document

# Ensure ROOT_DIR is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from retrieval import (
    tokenize_text,
    get_doc_hash,
    HybridRetriever,
    AgenticSearchLoop,
    build_chunks_pymupdf_md,
)
from evaluation.suite.enrich_chunk_ids_v2 import squash_compact
from models import ContextEvaluationStatus, DecomposedSubqueries
from policy import Stage

@pytest.fixture
def anyio_backend():
    return "asyncio"

def test_tokenize_text():
    assert tokenize_text("Hello, World! 123") == ["hello", "world", "123"]

def test_get_doc_hash():
    doc1 = Document(page_content="content", metadata={"source": "file1.pdf", "page": 2})
    doc2 = Document(page_content="content", metadata={"source": "file1.pdf", "page": 2})
    doc3 = Document(page_content="different content", metadata={"source": "file1.pdf", "page": 2})
    
    assert get_doc_hash(doc1) == get_doc_hash(doc2)
    assert get_doc_hash(doc1) != get_doc_hash(doc3)

def test_rrf_fusion_ordering():
    retriever = HybridRetriever(MagicMock(), [], MagicMock())
    
    doc_a = Document(page_content="doc a", metadata={"source": "a"})
    doc_b = Document(page_content="doc b", metadata={"source": "b"})
    
    # Dense results: doc_a is rank 1, doc_b is rank 2
    dense_results = [(doc_a, 0.9), (doc_b, 0.8)]
    
    # Sparse results: index 0 (doc_b) is rank 1, index 1 (doc_a) is rank 3 (not in list or low rank)
    retriever.chunks = [doc_b, doc_a]
    sparse_results = [(0, 0.95)]  # Only doc_b matches sparse search
    
    fused = retriever._rrf_fusion(dense_results, sparse_results, rrf_k=60)
    
    # RRF scores check:
    # doc_a: dense=0, sparse=None => 1/61 = 0.01639
    # doc_b: dense=1, sparse=0 => 1/62 + 1/61 = 0.03252
    # Therefore doc_b should be ordered first
    assert fused[0] == doc_b
    assert fused[1] == doc_a

def test_hybrid_retriever_search():
    mock_vs = MagicMock()
    mock_bm25 = MagicMock()
    
    doc_dense = Document(page_content="dense doc text", metadata={"source": "a"})
    doc_sparse = Document(page_content="sparse doc text", metadata={"source": "b"})
    
    mock_vs.similarity_search_with_score.return_value = [(doc_dense, 0.8)]
    mock_bm25.get_scores.return_value = [0.0, 1.5]
    
    chunks = [doc_dense, doc_sparse]
    retriever = HybridRetriever(mock_vs, chunks, mock_bm25)
    
    mock_vs.similarity_search.return_value = [doc_dense]
    assert retriever.dense_search("query") == [doc_dense]
    assert retriever.sparse_search("query", k=1) == [doc_sparse]
    
    results = retriever.hybrid_search("query")
    assert len(results) > 0
    assert doc_dense in results or doc_sparse in results


def test_splade_is_opt_in_and_reversible(monkeypatch):
    docs = [Document(page_content=f"doc {i}", metadata={"source": str(i)}) for i in range(3)]
    store = MagicMock()
    store.similarity_search_with_score.return_value = [(docs[0], 0.1), (docs[1], 0.2)]
    bm25 = MagicMock()
    bm25.get_scores.return_value = [0.0, 0.0, 1.0]
    retriever = HybridRetriever(store, docs, bm25)
    splade = MagicMock(return_value=[1])
    monkeypatch.setattr(retriever, "_splade_ranked", splade)
    monkeypatch.delenv("KSTATE_SPLADE", raising=False)

    assert retriever.hybrid_search("query", k=2)[0] is docs[0]
    splade.assert_not_called()
    monkeypatch.setenv("KSTATE_SPLADE", "1")
    assert retriever.hybrid_search("query", k=2)[0] is docs[1]
    splade.assert_called_once_with("query", 2)
    splade.side_effect = RuntimeError("SPLADE unavailable")
    with pytest.raises(RuntimeError, match="SPLADE unavailable"):
        retriever.hybrid_search("query", k=2)
    monkeypatch.delenv("KSTATE_SPLADE")
    assert retriever.hybrid_search("query", k=2)[0] is docs[0]


@pytest.mark.anyio
async def test_agentic_search_loop_decompose():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    mock_router.ainvoke_prompt = AsyncMock(
        return_value=DecomposedSubqueries(subqueries=["subquery 1", "subquery 2"])
    )
    
    loop = AgenticSearchLoop(mock_retriever, AsyncMock(), mock_router)
    res = await loop.decompose_question("main question")
    
    assert res == ["subquery 1", "subquery 2"]
    mock_router.ainvoke_prompt.assert_called_once_with(
        stage=Stage.QUERY_REWRITE,
        prompt=loop.decompose_prompt,
        payload={"question": "main question", "previous": ""},
        structured_model=DecomposedSubqueries,
        config=None
    )

@pytest.mark.anyio
async def test_agentic_search_loop_decompose_failure_fallback():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    mock_router.ainvoke_prompt = AsyncMock(side_effect=Exception("API limit"))
    
    loop = AgenticSearchLoop(mock_retriever, AsyncMock(), mock_router)
    res = await loop.decompose_question("main question")
    
    # Verify fallback returns the input question
    assert res == ["main question"]

@pytest.mark.anyio
async def test_agentic_search_loop_self_edit():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    mock_router.ainvoke_text = AsyncMock(return_value="edited context content")
    
    loop = AgenticSearchLoop(mock_retriever, MagicMock(), mock_router)
    res = await loop.self_edit_context("raw context", "original question")
    
    assert res == "edited context content"
    mock_router.ainvoke_text.assert_called_once_with(
        stage=Stage.REFINEMENT,
        prompt=loop.edit_prompt,
        payload={"original_question": "original question", "context": "raw context"},
        config=None
    )

@pytest.mark.anyio
async def test_agentic_search_loop_evaluate():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    mock_router.ainvoke_prompt = AsyncMock(
        return_value=ContextEvaluationStatus(status="COMPLETE", missing="none", confidence=0.95)
    )
    
    loop = AgenticSearchLoop(mock_retriever, MagicMock(), mock_router)
    res = await loop.evaluate_context("question", "context")
    
    assert res == {"status": "COMPLETE", "missing": "none", "confidence": 0.95}
    mock_router.ainvoke_prompt.assert_called_once_with(
        stage=Stage.INTENT,
        prompt=loop.eval_prompt,
        payload={"question": "question", "context": "context"},
        structured_model=ContextEvaluationStatus,
        config=None
    )

@pytest.mark.anyio
async def test_agentic_search_loop_evaluate_failure_fallback():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    mock_router.ainvoke_prompt = AsyncMock(side_effect=Exception("Failed connection"))
    
    loop = AgenticSearchLoop(mock_retriever, MagicMock(), mock_router)
    res = await loop.evaluate_context("question", "context")
    
    assert res == {"status": "PARTIAL", "missing": "Evaluation failure fallback", "confidence": 0.5}

@pytest.mark.anyio
async def test_agentic_search_loop_fetch_subquery():
    mock_retriever = MagicMock()
    mock_web_search = AsyncMock()
    mock_router = MagicMock()
    
    doc_local = Document(page_content="local text")
    doc_web = Document(page_content="web text")
    
    mock_retriever.hybrid_search.return_value = [doc_local]
    mock_web_search.return_value = [doc_web]
    
    loop = AgenticSearchLoop(mock_retriever, mock_web_search, mock_router)
    docs = await loop._async_fetch_subquery("subquery")
    
    assert doc_local in docs
    assert doc_web in docs
    mock_retriever.hybrid_search.assert_called_once_with("subquery")
    mock_web_search.assert_called_once_with("subquery")

@pytest.mark.anyio
async def test_semaphore_concurrency_limit():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    
    active_count = 0
    max_active = 0
    
    async def slow_web_search(sq):
        nonlocal active_count, max_active
        active_count += 1
        max_active = max(max_active, active_count)
        await asyncio.sleep(0.01)
        active_count -= 1
        return []
        
    loop = AgenticSearchLoop(
        mock_retriever,
        slow_web_search,
        mock_router,
        max_concurrent_subqueries=2
    )
    
    tasks = [loop._async_fetch_subquery(f"sq {i}") for i in range(4)]
    await asyncio.gather(*tasks)
    
    assert max_active <= 2

@pytest.mark.anyio
async def test_duplicate_document_removal():
    mock_retriever = MagicMock()
    mock_router = MagicMock()
    
    doc_init = Document(page_content="doc text", metadata={"source": "doc1.pdf", "page": 1})
    doc_duplicate = Document(page_content="doc text", metadata={"source": "doc1.pdf", "page": 1})
    
    mock_router.ainvoke_prompt = AsyncMock()
    mock_router.ainvoke_prompt.side_effect = [
        ContextEvaluationStatus(status="INSUFFICIENT", missing="info", confidence=0.1),
        DecomposedSubqueries(subqueries=["sub 1"]),
        ContextEvaluationStatus(status="COMPLETE", missing="", confidence=0.9),
    ]
    mock_router.ainvoke_text = AsyncMock(return_value="edited")
    mock_retriever.hybrid_search.return_value = [doc_duplicate]
    
    loop = AgenticSearchLoop(mock_retriever, AsyncMock(return_value=[]), mock_router, max_turns=2)
    res = await loop.agentic_search("question", initial_docs=[doc_init])
    
    # Verify duplicates are dropped (only 1 doc remains in list)
    assert len(res["all_docs"]) == 1

@pytest.mark.anyio
async def test_agentic_search_legacy_stub_contract():
    # agentic_search is a deprecated stub; multi-turn execution now lives in
    # the StateGraph nodes (covered by test_graph_unit.py). Verify its contract.
    doc = Document(page_content="initial doc text")
    loop = AgenticSearchLoop(MagicMock(), AsyncMock(), MagicMock(), max_turns=0)
    res = await loop.agentic_search("q", initial_docs=[doc])

    assert res["all_docs"] == [doc]
    assert res["context"] == "initial doc text"
    assert res["turns"] == 1
    assert res["evaluation"]["status"] == "COMPLETE"

    res_empty = await loop.agentic_search("q", initial_docs=None)
    assert res_empty["all_docs"] == []
    assert res_empty["context"] == ""

@pytest.mark.anyio
async def test_agentic_search_initial_docs_none():
    mock_router = MagicMock()
    mock_router.ainvoke_prompt = AsyncMock(
        return_value=ContextEvaluationStatus(status="COMPLETE", missing="", confidence=0.99)
    )
    
    loop = AgenticSearchLoop(MagicMock(), AsyncMock(), mock_router, max_turns=1)
    res = await loop.agentic_search("q", initial_docs=None)
    
    assert res["all_docs"] == []
    assert res["context"] == ""
    assert res["turns"] == 1

@pytest.mark.anyio
async def test_async_fetch_subquery_merges_local_and_web():
    doc_local = Document(page_content="local evidence")
    doc_web = Document(page_content="web evidence")

    mock_retriever = MagicMock()
    mock_retriever.hybrid_search.return_value = [doc_local]

    loop = AgenticSearchLoop(mock_retriever, AsyncMock(return_value=[doc_web]), MagicMock())
    docs = await loop._async_fetch_subquery("sub question")

    assert doc_local in docs
    assert doc_web in docs

@pytest.mark.anyio
async def test_decompose_question_fallback_on_error():
    mock_router = MagicMock()
    mock_router.ainvoke_prompt = AsyncMock(side_effect=Exception("LLM down"))

    loop = AgenticSearchLoop(MagicMock(), AsyncMock(), mock_router)
    subqueries = await loop.decompose_question("original question")

    assert subqueries == ["original question"]


def test_pymupdf_page_number_is_one_based(tmp_path):
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    text = "# Section\n" + ("evidence body " * 12)
    with patch("pymupdf4llm.to_markdown", return_value=[{"metadata": {"page_number": 7}, "text": text}]):
        docs = build_chunks_pymupdf_md(str(tmp_path))
    assert len(docs) == 1
    assert docs[0].metadata["page"] == 6
    # `page_end` used to be asserted as 7 here, which PINNED THE DEFECT: `page` was
    # converted to 0-based while `page_end` was left 1-based, so a section printed on
    # a single page claimed a two-page span. Both keys are 0-based now, so a
    # single-page section has page_end == page.
    assert docs[0].metadata["page_end"] == 6
    assert docs[0].metadata["page_end"] == docs[0].metadata["page"]
    assert "pp.7-7" in docs[0].page_content


def test_pymupdf_page_span_is_inclusive_and_zero_based(tmp_path):
    """A section printed pp.7-9 is 0-based pages 6..8 - a span of 3, not 4.

    This is the invariant that caught the mixed base: before the fix the span was
    computed as page_end - page and every chunk overstated it by one page.
    """
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    text = "# A\n" + ("body a " * 40)
    # Body text must exist on EACH page: the sectioner advances cur_start/cur_end
    # only on lines it actually sees, so empty pages do not extend the span. One
    # heading only - a second heading would start a NEW section, and docs[0] would
    # then correctly be a single-page section.
    pages = [{"metadata": {"page_number": 7}, "text": text},
             {"metadata": {"page_number": 8}, "text": "continued body on page eight " * 5},
             {"metadata": {"page_number": 9}, "text": "continued body on page nine " * 5}]
    with patch("pymupdf4llm.to_markdown", return_value=pages):
        docs = build_chunks_pymupdf_md(str(tmp_path))
    assert docs, "expected at least one chunk"
    for d in docs:
        pg, pe = d.metadata["page"], d.metadata["page_end"]
        assert pg == 6, "printed page 7 is 0-based index 6"
        assert pe == 8, "printed page 9 is 0-based index 8"
        assert pe - pg == 2, "pp.7-9 spans 3 pages, so the 0-based span is 2"


# --- citation rendering -------------------------------------------------
#
# The page-base fix changed the field that feeds every citation a user could ever
# see, and nothing in the suite covered that path: retrieval was provably
# bit-identical after the fix, which means the suite would have been equally green
# with the bug present. These tests pin the rendering invariant directly.
#
# The invariant: the page range STAMPED IN THE CHUNK HEADER (`pp.A-B`, which is
# what a human cites) must equal the page metadata CONVERTED TO PRINTED PAGES.
# Consumers convert with `metadata['page'] + 1` (evaluation/metrics.py:14,
# benchmark_retrieval.py:101, retriever_ablation.py, retrieval_metrics*.py), so a
# one-base error anywhere makes a citation point at the wrong page while retrieval
# looks perfectly healthy.

_HEADER_PAGES = re.compile(r"\|\s*pp\.(\d+)-(\d+)\s*\]")


def printed_page_range(doc) -> tuple:
    """What a citation would show, derived the way every consumer derives it."""
    return doc.metadata.get("page", -1) + 1, doc.metadata.get("page_end", -1) + 1


def test_citation_page_matches_the_stamped_header(tmp_path):
    """Single-page section: header pp.7-7 must render as page 7, not 6 or 8."""
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    text = "# Section\n" + ("body " * 40)
    with patch("pymupdf4llm.to_markdown", return_value=[{"metadata": {"page_number": 7}, "text": text}]):
        docs = build_chunks_pymupdf_md(str(tmp_path))
    assert docs
    for d in docs:
        m = _HEADER_PAGES.search(d.page_content.split("\n", 1)[0])
        assert m, "chunk must carry a pp.A-B header for a citation to resolve"
        want = (int(m.group(1)), int(m.group(2)))
        assert printed_page_range(d) == want, (
            "citation would show %s but the chunk is stamped pp.%d-%d"
            % (printed_page_range(d), want[0], want[1]))


def test_citation_page_matches_header_for_multipage_section(tmp_path):
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    text = "# A\n" + ("body a " * 40)
    pages = [{"metadata": {"page_number": 7}, "text": text},
             {"metadata": {"page_number": 8}, "text": "body on eight " * 10},
             {"metadata": {"page_number": 9}, "text": "body on nine " * 10}]
    with patch("pymupdf4llm.to_markdown", return_value=pages):
        docs = build_chunks_pymupdf_md(str(tmp_path))
    assert docs
    for d in docs:
        m = _HEADER_PAGES.search(d.page_content.split("\n", 1)[0])
        assert m
        assert printed_page_range(d) == (int(m.group(1)), int(m.group(2)))


def test_citation_invariant_holds_across_the_shipped_corpus():
    """Integration check against chunks.pkl, if the artifact is present.

    This is the assertion that the earlier suite could not make. It reads the real
    corpus rather than a fixture, so it would have caught the mixed base on every
    chunk instead of leaving it to a manual audit.
    """
    p = Path(__file__).resolve().parent.parent / "chunks.pkl"
    if not p.exists():
        pytest.skip("chunks.pkl not built; run the ingest pipeline first")
    with p.open("rb") as fh:
        chunks = pickle.load(fh)
    assert chunks, "corpus is empty"

    bad = []
    for i, d in enumerate(chunks):
        m = _HEADER_PAGES.search(d.page_content.split("\n", 1)[0])
        if not m:
            continue
        want = (int(m.group(1)), int(m.group(2)))
        got = printed_page_range(d)
        if got != want:
            bad.append({"pos": i, "rendered": got, "stamped": want})
    assert not bad, (
        "%d of %d chunks would render a citation pointing at the wrong page, e.g. %s"
        % (len(bad), len(chunks), bad[:3]))


def test_pymupdf_legacy_page_key_is_supported(tmp_path):
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    text = "# Section\n" + ("evidence body " * 12)
    with patch("pymupdf4llm.to_markdown", return_value=[{"metadata": {"page": 9}, "text": text}]):
        docs = build_chunks_pymupdf_md(str(tmp_path))
    assert docs[0].metadata["page"] == 8
    assert docs[0].metadata["page_end"] == 8


def test_pymupdf_missing_page_metadata_fails_closed(tmp_path):
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    with patch("pymupdf4llm.to_markdown", return_value=[{"metadata": {}, "text": "# Section\nbody"}]):
        with pytest.raises(ValueError, match="missing physical page metadata"):
            build_chunks_pymupdf_md(str(tmp_path))


def test_pymupdf_page_metadata_fix_preserves_geometry(tmp_path):
    (tmp_path / "book1.pdf").write_bytes(b"pdf")
    text = "# Section\n" + ("evidence body " * 40)
    with patch("pymupdf4llm.to_markdown", return_value=[{"metadata": {"page_number": 7}, "text": text}]):
        first = build_chunks_pymupdf_md(str(tmp_path))
    with patch("pymupdf4llm.to_markdown", return_value=[{"metadata": {"page_number": 8}, "text": text}]):
        second = build_chunks_pymupdf_md(str(tmp_path))
    assert len(first) == len(second)
    assert [len(doc.page_content.split("\n", 1)[1]) for doc in first] == [len(doc.page_content.split("\n", 1)[1]) for doc in second]
    assert [doc.page_content.split("\n", 1)[1] for doc in first] == [doc.page_content.split("\n", 1)[1] for doc in second]


def test_g076_compact_fused_token_normalization():
    assert squash_compact("context vectorc") == squash_compact("context vector **_c_**")


# --- BM25 zero-score padding must not earn RRF credit -----------------------
# A query with no lexical match used to pad the sparse list with index-ordered
# chunks (0, 1, 2 ... = book1 front matter), and _rrf_fusion credited each of
# them 1/(60+rank+1). Verified: 60/60 padded and 12/12 front matter in the graded
# top 12 for a gibberish query before the fix.

def _fake_retriever(bm25_scores):
    r = HybridRetriever.__new__(HybridRetriever)
    r.chunks = [Document(page_content="c%d" % i, metadata={"source": "book1.pdf", "page": i})
                for i in range(len(bm25_scores))]
    return r


def test_sparse_ranking_excludes_zero_score_padding():
    r = _fake_retriever([0.0] * 200)
    # only indices 150 and 151 actually matched
    scores = [0.0] * 200
    scores[150] = 3.0
    scores[151] = 1.0
    ranked = r._sparse_ranked(scores, 60)
    assert ranked == [(150, 3.0), (151, 1.0)], ranked


def test_sparse_ranking_respects_target_k_after_filtering():
    r = _fake_retriever([0.0] * 200)
    scores = [0.0] * 200
    for i in range(100):
        scores[i] = float(i + 1)
    ranked = r._sparse_ranked(scores, 60)
    assert len(ranked) == 60
    assert min(i for i, _ in ranked) == 40          # top 60 of the 100 real hits
    assert all(s > 0.0 for _, s in ranked)


def test_sparse_ranking_empty_when_no_lexical_match():
    r = _fake_retriever([0.0] * 50)
    assert r._sparse_ranked([0.0] * 50, 60) == []


def test_zero_score_docs_earn_no_rrf_credit():
    """The padding chunks must not be able to outrank a real dense hit."""
    r = _fake_retriever([0.0] * 120)
    dense = [(Document(page_content="real", metadata={"source": "book2.pdf", "page": 5}), 0.9)]
    dense_rank = 8
    real_id = get_doc_hash(dense[0][0])
    out = r._rrf_fusion(dense, [(i, 0.0) for i in range(60)], target_k=12)
    # front-matter padding must not appear at all
    assert all(get_doc_hash(d) != get_doc_hash(r.chunks[0]) for d in out)
    # and the genuine dense hit must survive into the graded window
    assert any(get_doc_hash(d) == real_id for d in out)

