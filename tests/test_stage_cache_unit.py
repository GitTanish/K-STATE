"""Unit tests for the content-addressed stage cache (no network)."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from config import config
from model_router import ModelRouter
from policy import Stage
from stage_cache import StageCache


class FakeVerdict(BaseModel):
    score: float
    reason: str = ""


def _messages(seed: str = "question") -> list:
    return [
        SystemMessage(content="grade these chunks"),
        HumanMessage(content=f"question: {seed}"),
    ]


@pytest.fixture
def cache(tmp_path):
    return StageCache(enabled=True, cache_dir=str(tmp_path / "sc"))


def test_structured_round_trip(cache):
    key = cache.key(Stage.DOC_GRADING, ["groq:m"], _messages())
    cache.set(key, FakeVerdict(score=0.9), structured_model=FakeVerdict)

    got = cache.get(key, structured_model=FakeVerdict)
    assert isinstance(got, FakeVerdict)
    assert got.score == 0.9
    assert cache.hits == 1


def test_changed_message_content_misses(cache):
    cache.set(
        cache.key(Stage.INTENT, ["groq:m"], _messages("a")),
        FakeVerdict(score=1.0),
        structured_model=FakeVerdict,
    )
    other = cache.key(Stage.INTENT, ["groq:m"], _messages("b"))
    assert cache.get(other, structured_model=FakeVerdict) is None
    assert cache.misses == 1


def test_model_matrix_in_key(cache):
    cache.set(
        cache.key(Stage.FINAL, ["groq:a"], _messages()),
        AIMessage(content="answer a"),
    )
    swapped = cache.key(Stage.FINAL, ["opencode:x-preview-f-free"], _messages())
    assert cache.get(swapped) is None


def test_schema_change_invalidates(cache):
    class OtherSchema(BaseModel):
        different_field: int

    cache.set(
        cache.key(Stage.DOC_GRADING, ["groq:m"], _messages(), structured_model=FakeVerdict),
        FakeVerdict(score=0.5),
        structured_model=FakeVerdict,
    )
    new_key = cache.key(Stage.DOC_GRADING, ["groq:m"], _messages(), structured_model=OtherSchema)
    assert new_key != cache.key(Stage.DOC_GRADING, ["groq:m"], _messages(), structured_model=FakeVerdict)
    assert cache.get(new_key, structured_model=OtherSchema) is None


def test_text_round_trip_reconstructs_aimessage(cache):
    original = AIMessage(content="final synthesis text")
    cache.set(cache.key(Stage.FINAL, ["groq:m"], _messages()), original)

    got = cache.get(cache.key(Stage.FINAL, ["groq:m"], _messages()))
    assert isinstance(got, AIMessage)
    assert got.content == "final synthesis text"
    # Cached hits carry no usage metadata -> zero tokens booked on replay.
    assert getattr(got, "usage_metadata", None) is None


def test_disabled_cache_never_stores(tmp_path):
    disabled = StageCache(enabled=False, cache_dir=str(tmp_path / "off"))
    key = disabled.key(Stage.INTENT, ["groq:m"], _messages())
    disabled.set(key, AIMessage(content="x"))
    assert disabled.get(key) is None


def test_corrupt_file_degrades_to_miss(cache):
    key = cache.key(Stage.INTENT, ["groq:m"], _messages())
    cache.set(key, AIMessage(content="ok"))
    path = cache._path(key)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    assert cache.get(key) is None


def test_clear_removes_entries(cache):
    for seed in ("a", "b"):
        cache.set(
            cache.key(Stage.INTENT, ["groq:m"], _messages(seed)),
            AIMessage(content="x"),
        )
    removed = cache.clear()
    assert removed == 2
    assert cache.stats()["entries_on_disk"] == 0


def test_router_reports_cache_stats():
    router = ModelRouter()
    stats = router.stage_cache_stats()
    assert set(stats) == {"enabled", "hits", "misses", "entries_on_disk", "dir"}
    assert stats["enabled"] is config.stage_cache_enabled
