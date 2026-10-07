import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_provider import _extract_content, _query_terms, _score_result


def test_extract_content_ranks_by_the_query_not_the_snippet():
    page = (
        "Site navigation and cookie consent dialog.\n"
        "This page explains the bias-variance decomposition in machine learning, "
        "trading model error against estimation error across training and test sets.\n"
        "Subscribe to our newsletter for weekly updates.\n"
        "The bias-variance decomposition splits expected prediction error into "
        "irreducible noise, squared bias, and variance."
    )
    picked = _extract_content(page, "bias-variance decomposition", 220)
    assert "bias-variance" in picked
    assert "cookie consent" not in picked
    assert "newsletter" not in picked


def test_extract_content_under_cap_is_untouched():
    text = "A short page about gradient descent and its learning rate."
    assert _extract_content(text, "gradient descent", 1500) == text


def test_extract_content_falls_back_to_head_when_nothing_matches():
    text = ("Totally unrelated opening sentence that mentions nothing useful here.\n"
            "Another line with no connection to the subject matter whatsoever.\n")
    picked = _extract_content(text, "EM algorithm gaussian mixture", 120)
    assert picked
    assert len(picked) <= 120


def test_acronyms_survive_stopword_filtering():
    terms = _query_terms("What is an SVM and how does SGD work?")
    assert "svm" in terms and "sgd" in terms
    assert "what" not in terms and "how" not in terms


def test_junk_domains_score_below_authoritative_ones():
    junk = _score_result("SVM explained", "support vector machines", "https://www.reddit.com/r/ml", "SVM")
    authoritative = _score_result("SVM explained", "support vector machines", "https://arxiv.org/abs/1234", "SVM")
    assert junk < authoritative