import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

import redis

from config import config
from models import QueryResponse


class CacheTier(Enum):
    HOT = "hot"
    WARM = "warm"
    COLD = "cold"
    SESSION = "session"


@dataclass
class CacheEntry:
    answer: str
    verdict: str
    refined_context: str
    agentic_turns: int
    timestamp: str
    hits: int = 1
    last_accessed: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, data: str) -> "CacheEntry":
        payload = json.loads(data)
        return cls(**payload)


class CacheManager:
    def __init__(self) -> None:
        self.redis: Optional[redis.Redis] = None
        self.enabled = False
        self._connect()

    def _connect(self) -> None:
        try:
            self.redis = redis.Redis(
                host=config.redis_host,
                port=config.redis_port,
                db=config.redis_db,
                decode_responses=True,
                socket_timeout=5,
            )
            self.redis.ping()
            self.enabled = True
        except Exception:
            self.enabled = False

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.lower().strip().encode()).hexdigest()

    def _get_key(self, question: str, tier: CacheTier) -> str:
        return f"crag:{tier.value}:{self._hash(question)}"

    def get(self, question: str) -> Optional[CacheEntry]:
        if not self.enabled or not self.redis:
            return None

        for tier in [CacheTier.HOT, CacheTier.WARM, CacheTier.COLD]:
            key = self._get_key(question, tier)
            cached = self.redis.get(key)
            if cached:
                entry = CacheEntry.from_json(cached)
                entry.hits += 1
                entry.last_accessed = datetime.now().isoformat()
                ttl = self._get_ttl(tier)
                self.redis.setex(key, ttl, entry.to_json())
                return entry
        return None

    def set(self, question: str, response: QueryResponse, tier: CacheTier = CacheTier.HOT) -> None:
        if not self.enabled or not self.redis:
            return

        entry = CacheEntry(
            answer=response.answer,
            verdict=response.verdict,
            refined_context="",
            agentic_turns=response.agentic_turns,
            timestamp=datetime.now().isoformat(),
        )

        key = self._get_key(question, tier)
        ttl = self._get_ttl(tier)
        self.redis.setex(key, ttl, entry.to_json())

    def _get_ttl(self, tier: CacheTier) -> int:
        ttl_map = {
            CacheTier.HOT: config.cache_ttl_hot,
            CacheTier.WARM: config.cache_ttl_warm,
            CacheTier.COLD: config.cache_ttl_cold,
            CacheTier.SESSION: 1800,
        }
        return ttl_map.get(tier, 3600)

    def get_stats(self) -> Dict[str, Any]:
        if not self.enabled or not self.redis:
            return {"enabled": False}

        stats: Dict[str, Any] = {"enabled": True}
        for tier in CacheTier:
            pattern = f"crag:{tier.value}:*"
            keys = list(self.redis.scan_iter(match=pattern, count=1000))
            stats[tier.value] = {
                "entries": len(keys),
                "sample": list(keys)[:3],
            }
        return stats

    def clear_tier(self, tier: CacheTier) -> None:
        if not self.enabled or not self.redis:
            return
        pattern = f"crag:{tier.value}:*"
        for key in self.redis.scan_iter(match=pattern):
            self.redis.delete(key)


cache_manager = CacheManager()
