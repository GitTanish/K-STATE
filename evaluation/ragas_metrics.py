"""Focused RAGAS metrics for CRAG-specific insights."""

from dataclasses import dataclass
from typing import Dict

from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness


@dataclass
class CRAGRAGASMetrics:
    """CRAG-specific metrics with clear interpretations."""

    context_precision: float = 0.0
    context_recall: float = 0.0
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_recall_valid: bool = False

    def to_dict(self) -> Dict:
        result = {
            "context_precision": self.context_precision,
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "overall": self.overall,
        }
        if self.context_recall_valid:
            result["context_recall"] = self.context_recall
        return result

    @property
    def overall(self) -> float:
        weights = {
            "context_precision": 0.35,
            "faithfulness": 0.25,
            "answer_relevancy": 0.25,
        }
        score = (
            weights["context_precision"] * self.context_precision
            + weights["faithfulness"] * self.faithfulness
            + weights["answer_relevancy"] * self.answer_relevancy
        )
        if self.context_recall_valid:
            score += 0.15 * self.context_recall
        return score

    def get_bottleneck(self) -> str:
        if self.context_precision < 0.6:
            return "CRAG_EVALUATOR"
        if self.faithfulness < 0.7:
            return "SENTENCE_FILTER"
        if self.answer_relevancy < 0.7:
            return "GENERATOR"
        if self.context_recall_valid and self.context_recall < 0.6:
            return "HYBRID_RETRIEVAL"
        return "BALANCED"
