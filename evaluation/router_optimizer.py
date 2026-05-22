import re
from typing import Dict, List


class RouterOptimizer:
    """Lightweight heuristics for adaptive thresholds and routing."""

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _detect_technical_density(self, query: str) -> float:
        tokens = self._tokenize(query)
        if not tokens:
            return 0.0

        technical_tokens = 0
        for t in tokens:
            if re.search(r"\d|_|-|/|\^", t):
                technical_tokens += 1
                continue
            if t.isupper() and len(t) > 1:
                technical_tokens += 1
                continue
            if len(t) > 10:
                technical_tokens += 1
                continue

        return technical_tokens / max(1, len(tokens))

    def _is_factual(self, query: str) -> bool:
        q = query.strip().lower()
        if q.endswith("?"):
            if q.startswith(("what ", "who ", "when ", "where ", "define ", "explain ")):
                return True
        return False

    def adaptive_threshold(self, query: str, scores: List[float]) -> Dict[str, float]:
        """Adjust thresholds based on query patterns and prior score range."""
        word_count = len(query.split())
        technical_density = self._detect_technical_density(query)

        if word_count > 15 or technical_density > 0.3:
            return {"upper_th": 0.55, "lower_th": 0.15}
        if word_count < 5:
            return {"upper_th": 0.75, "lower_th": 0.25}

        return {"upper_th": 0.65, "lower_th": 0.2}

    def route_retriever(self, query: str, query_type: str) -> str:
        """Route to a retriever based on query characteristics."""
        technical_density = self._detect_technical_density(query)

        if technical_density > 0.4:
            return "hybrid"
        if query_type == "factual" or self._is_factual(query):
            return "sparse"
        return "dense"
