"""Content-addressed cache for ModelRouter stage invocations.

Cache key = sha256 over canonical JSON of: stage name, resolved model matrix,
serialized messages, structured-output schema, temperature, max_tokens.
Every freshness-relevant input lives INSIDE the key, so a stale hit is
structurally impossible - prompt edits, model swaps, schema changes and index
rebuilds all change the prompts and therefore miss naturally. No TTL needed.

Storage: one JSON file per key under config.stage_cache_dir, written atomically
(tempfile + os.replace) so concurrent stage calls never corrupt state.
Only SUCCESSFUL results are stored; failed calls re-execute so rotation and
backoff semantics stay fully live.

Token accounting note: cache hits reconstruct an AIMessage without usage
metadata, so _record_usage() correctly books zero tokens - a replayed answer
cost nothing today.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, Type

from langchain_core.messages import AIMessage, BaseMessage

from config import config
from policy import Stage

logger = logging.getLogger("k_state.stage_cache")


def _flatten_content(content: Any) -> str:
    if isinstance(content, list):
        return "".join(str(getattr(p, "text", p)) for p in content)
    return str(content)


def _message_payload(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    return [
        {"role": getattr(m, "type", ""), "content": _flatten_content(m.content)}
        for m in messages
    ]


def _schema_fingerprint(structured_model: Optional[Type[Any]]) -> Optional[str]:
    """Schema JSON when available; class-name fallback for plain-class stubs."""
    if structured_model is None:
        return None
    if hasattr(structured_model, "model_json_schema"):
        return json.dumps(structured_model.model_json_schema(), sort_keys=True)
    return getattr(structured_model, "__name__", str(structured_model))


class StageCache:
    """Disk-backed exact-match cache keyed by full semantic invocation inputs."""

    def __init__(
        self,
        enabled: Optional[bool] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.enabled = (
            config.stage_cache_enabled if enabled is None else enabled
        )
        self.cache_dir = cache_dir or config.stage_cache_dir
        self.hits = 0
        self.misses = 0

    def key(
        self,
        stage: Stage,
        models: List[str],
        messages: List[BaseMessage],
        structured_model: Optional[Type[Any]] = None,
        max_tokens: int = 2048,
    ) -> str:
        payload = {
            "stage": stage.name,
            "models": sorted(set(models)),
            "messages": _message_payload(messages),
            "schema": _schema_fingerprint(structured_model),
            "temperature": config.llm_temperature,
            "max_tokens": max_tokens,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.json")

    def get(self, key: str, structured_model: Optional[Type[Any]] = None) -> Optional[Any]:
        if not self.enabled:
            return None
        try:
            with open(self._path(key), "r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            self.misses += 1
            return None

        kind = record.get("kind")
        payload = record.get("payload")
        try:
            if kind == "structured" and structured_model is not None:
                value = structured_model.model_validate_json(payload)
            elif kind == "text":
                value = AIMessage(content=payload)
            else:
                self.misses += 1
                return None
        except Exception:
            # Corrupt entry or drifted schema encoding: safer to recompute.
            self.misses += 1
            return None

        self.hits += 1
        logger.info(f"Stage cache HIT {key[:12]} ({kind})")
        return value

    def set(self, key: str, value: Any, structured_model: Optional[Type[Any]] = None) -> None:
        if not self.enabled:
            return

        if structured_model is not None and hasattr(value, "model_dump_json"):
            record = {"kind": "structured", "payload": value.model_dump_json()}
        elif isinstance(value, AIMessage):
            record = {"kind": "text", "payload": _flatten_content(value.content)}
        else:
            return

        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False)
            os.replace(tmp_path, self._path(key))
        except OSError:
            logger.warning("Stage cache write failed for %s (disk issue?)", key[:12])

    def stats(self) -> Dict[str, Any]:
        entries = 0
        if os.path.isdir(self.cache_dir):
            entries = sum(1 for f in os.listdir(self.cache_dir) if f.endswith(".json"))
        return {
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
            "entries_on_disk": entries,
            "dir": self.cache_dir,
        }

    def clear(self) -> int:
        """Drop every cached entry (e.g. after a deliberate prompt redesign)."""
        removed = 0
        if not os.path.isdir(self.cache_dir):
            return removed
        for name in os.listdir(self.cache_dir):
            if name.endswith(".json"):
                try:
                    os.remove(os.path.join(self.cache_dir, name))
                    removed += 1
                except OSError:
                    pass
        return removed


stage_cache = StageCache()
