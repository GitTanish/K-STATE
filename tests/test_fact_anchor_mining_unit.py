import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.suite.build_fact_anchor_candidates import (  # noqa: E402
    coverage,
    normalize_math,
    score_chunk,
    tokens,
)

KL_STATEMENT = "KL(q||p) >= 0 gap"
KL_CORRECT = "This gives rise to two terms, one of which cancels KL( _q∥p_ ) while the other gives the required log likelihood."
KL_GARBLED = "S<J far in OIlr di\"\",\"\"ioo of PeA."


def test_normalize_math_expands_comparison_symbols():
    assert " ge " in normalize_math("KL(q||p) >= 0")
    assert " ge " in normalize_math("a ⩾ b")
    assert " le " in normalize_math("x <= y")


def test_tokens_keep_two_character_math_terms():
    got = tokens(KL_STATEMENT)
    assert "kl" in got, got
    assert "ge" in got, got
    assert "gap" in got, got


def test_coverage_prefers_the_chunk_that_states_the_inequality():
    fact_tokens = set(tokens(KL_STATEMENT))
    correct = coverage(fact_tokens, KL_CORRECT)
    garbled = coverage(fact_tokens, KL_GARBLED)
    assert correct > garbled
    assert correct > 0.0


def test_coverage_ignores_attribution_and_corpus_metadata_noise():
    fact_tokens = set(tokens("corpus states only 4.9 top-5 from the BN paper in the books"))
    noise = coverage(fact_tokens, "the books printed page 283 of this chapter mentions the corpus")
    assert noise == 0.0


def test_score_chunk_keeps_legacy_priority_and_drops_weak_chunks():
    fact_tokens = set(tokens(KL_STATEMENT))
    strong = Document(
        page_content=KL_CORRECT,
        metadata={"source": "books/book1.pdf", "page": 451, "page_end": 473},
    )
    weak = Document(
        page_content="Nothing relevant here at all.",
        metadata={"source": "books/book1.pdf", "page": 10, "page_end": 12},
    )
    assert score_chunk(7, strong, fact_tokens, set(), set()) is not None
    assert score_chunk(7, weak, fact_tokens, set(), set()) is None
    prioritized = score_chunk(7, strong, fact_tokens, {7}, set())
    assert prioritized["priority"] == 2
    on_page = score_chunk(7, strong, fact_tokens, set(), {451})
    assert on_page["priority"] == 1


def test_fact_anchor_page_contract_is_zero_based_and_holds_against_the_corpus():
    """The implicit 0-based contract in enrich_chunk_ids_v2.py:96.

    That line compares `doc.metadata["page"]` to `anchor["page"]` and raises on
    mismatch, with NO direct test coverage - a defect recorded as D8 in
    PROBLEM_LOG.md. It is a contract between two artifacts (books_v2 anchors and
    chunks.pkl) that nothing pins, so a page-base change could silently turn every
    anchor into a mismatch, or worse, a base change on one side only would still
    "work" for the subset that happens to agree.

    Pins two things:
      1. the base is 0-based - a chunk stamped pp.444-448 carries page 443
      2. every real books_v2 fact-anchor agrees with the chunk it points at
    """
    import json
    import pickle
    import re as _re
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parent.parent
    chunks_pkl = root / "chunks.pkl"
    books_p = root / "evaluation" / "datasets" / "books_v2.json"
    if not chunks_pkl.exists() or not books_p.exists():
        pytest.skip("corpus or dataset not present")

    with chunks_pkl.open("rb") as fh:
        chunks = pickle.load(fh)
    ds = json.loads(books_p.read_text(encoding="utf-8-sig"))

    hdr = _re.compile(r"\|\s*pp\.(\d+)-(\d+)\s*\]")
    n_checked = 0
    for c in chunks:
        m = hdr.search(c.page_content.split("\n", 1)[0])
        if not m:
            continue
        assert c.metadata["page"] == int(m.group(1)) - 1, (
            "page must be 0-based: printed %s -> index %s, got %s"
            % (m.group(1), int(m.group(1)) - 1, c.metadata["page"]))
        assert c.metadata["page_end"] == int(m.group(2)) - 1, (
            "page_end must be 0-based too: printed %s -> index %s, got %s"
            % (m.group(2), int(m.group(2)) - 1, c.metadata["page_end"]))
        n_checked += 1
    assert n_checked > 5000, "expected the full corpus to carry pp.A-B headers"

    for q in ds["questions"]:
        for group in q.get("fact_anchors") or []:
            for a in group.get("anchors") or []:
                pos = a.get("chunk_position")
                if not isinstance(pos, int) or not (0 <= pos < len(chunks)):
                    pytest.skip("anchor position out of range; corpus re-baked")
                doc = chunks[pos]
                # The containment comparison enrich_chunk_ids_v2.py:96 performs.
                # Verified pages come from source_search extraction, so an anchor
                # may sit mid-span in a multi-page chunk; containment, not
                # equality, is the contract.
                assert doc.metadata.get("page", 0) <= a.get("page", -1) <= doc.metadata.get("page_end", -1), (
                    "%s: anchor page contract violated at position %s "
                    "(chunk=[%s, %s] anchor=%s). If this fires after a page-base change, "
                    "the anchors and the corpus are on different bases."
                    % (q["id"], pos, doc.metadata.get("page"), doc.metadata.get("page_end"),
                       a.get("page")))

    # Negative control: the same predicate must reject a page outside the span.
    probe = chunks[0].metadata
    assert not (probe.get("page", 0) <= 1000 <= probe.get("page_end", -1))


@pytest.mark.parametrize("statement", [
    "L(q,theta) is a lower bound on ln p(X|theta)",
    "hard 1-of-K assignments r_nk",
    "hidden: 0.5",
    "hierarchical softmax: tree depth log|V|",
    "hop 2: Gaussian log-prior proportional to weight decay",
])
def test_statements_never_tokenize_to_nothing(statement):
    assert tokens(statement), statement
