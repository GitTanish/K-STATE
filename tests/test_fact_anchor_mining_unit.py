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


@pytest.mark.parametrize("statement", [
    "L(q,theta) is a lower bound on ln p(X|theta)",
    "hard 1-of-K assignments r_nk",
    "hidden: 0.5",
    "hierarchical softmax: tree depth log|V|",
    "hop 2: Gaussian log-prior proportional to weight decay",
])
def test_statements_never_tokenize_to_nothing(statement):
    assert tokens(statement), statement
