import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

from config import config
from models import State


class MetricsLogger:
    """Simple JSON logger for per-query metrics."""

    def __init__(self, log_path: str = "metrics/queries.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(exist_ok=True)

    def log_query(self, state: State, latency_ms: float, metrics: Optional[Dict] = None) -> Dict:
        strips = state.get("strips", [])
        kept_strips = state.get("kept_strips", [])
        doc_scores = state.get("doc_scores", [])
        upper_th = state.get("upper_th", config.upper_th)
        lower_th = state.get("lower_th", config.lower_th)

        entry = {
            "timestamp": datetime.now().isoformat(),
            "question": state["question"],
            "verdict": state.get("verdict"),
            "reason": state.get("reason"),
            "score_distribution": {
                "doc_scores": doc_scores,
                "max_score": max(doc_scores) if doc_scores else 0,
                "min_score": min(doc_scores) if doc_scores else 0,
                "avg_score": sum(doc_scores) / len(doc_scores) if doc_scores else 0,
                "above_upper": sum(1 for s in doc_scores if s > upper_th),
                "below_lower": sum(1 for s in doc_scores if s < lower_th),
            },
            "verdict_metrics": {
                "is_correct": state.get("verdict") == "CORRECT",
                "is_ambiguous": state.get("verdict") == "AMBIGUOUS",
                "is_incorrect": state.get("verdict") == "INCORRECT",
            },
            "retrieval_metrics": {
                "docs_retrieved": len(state.get("docs", [])),
                "good_docs_count": len(state.get("good_docs", [])),
                "good_ratio": len(state.get("good_docs", [])) / max(1, len(state.get("docs", []))),
                "route": state.get("retrieval_route", ""),
            },
            "filter_metrics": {
                "total_sentences": len(strips),
                "kept_sentences": len(kept_strips),
                "keep_ratio": len(kept_strips) / max(1, len(strips)),
                "compression_ratio": 1 - (len(kept_strips) / max(1, len(strips))),
            },
            "agentic_metrics": {
                "turns": state.get("agentic_turns", 0),
                "subqueries": len(state.get("subqueries", [])),
                "used_web": len(state.get("web_docs", [])) > 0,
            },
            "performance_metrics": {
                "latency_ms": latency_ms,
                "cached": state.get("cached", False),
                "total_tokens": state.get("total_tokens", 0),
                "prompt_tokens": state.get("prompt_tokens", 0),
                "completion_tokens": state.get("completion_tokens", 0),
            },
        }

        if metrics:
            entry["ragas_metrics"] = metrics

        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

        return entry

    def get_verdict_distribution(self, hours: int = 24) -> Dict:
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
        counts = {"CORRECT": 0, "AMBIGUOUS": 0, "INCORRECT": 0}

        if not self.log_path.exists():
            return counts

        with open(self.log_path, "r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                    if entry.get("timestamp", "") >= cutoff:
                        verdict = entry.get("verdict")
                        if verdict in counts:
                            counts[verdict] += 1
                except Exception:
                    continue

        return counts

    def get_health_check(self) -> Dict:
        dist = self.get_verdict_distribution(hours=168)
        total = sum(dist.values())

        if total == 0:
            return {"status": "insufficient_data", "message": "No queries logged"}

        correct_rate = dist["CORRECT"] / total
        incorrect_rate = dist["INCORRECT"] / total
        ambiguous_rate = dist["AMBIGUOUS"] / total

        recommendations = []
        if correct_rate < 0.5:
            recommendations.append(
                "CORRECT rate below 50% - thresholds or index quality need tuning"
            )
        if incorrect_rate > 0.3:
            recommendations.append(
                "INCORRECT rate above 30% - consider upgrading embeddings"
            )
        if 0.5 <= correct_rate <= 0.7 and incorrect_rate < 0.2:
            recommendations.append("Healthy verdict distribution")

        return {
            "total_queries": total,
            "correct_rate": correct_rate,
            "ambiguous_rate": ambiguous_rate,
            "incorrect_rate": incorrect_rate,
            "recommendations": recommendations,
            "status": "healthy" if not recommendations else "needs_tuning",
        }

    def analyze_thresholds(self) -> Dict:
        if not self.log_path.exists():
            return {"error": "No logs found"}

        all_scores = []
        verdict_by_max_score = {"CORRECT": [], "AMBIGUOUS": [], "INCORRECT": []}

        with open(self.log_path, "r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                    scores = entry.get("score_distribution", {}).get("doc_scores", [])
                    verdict = entry.get("verdict")

                    if scores and verdict:
                        max_score = max(scores)
                        all_scores.append(max_score)
                        verdict_by_max_score[verdict].append(max_score)
                except Exception:
                    continue

        if not all_scores:
            return {"error": "No score data found"}

        correct_scores = verdict_by_max_score["CORRECT"]
        incorrect_scores = verdict_by_max_score["INCORRECT"]

        recommendation = {}
        if correct_scores and incorrect_scores:
            optimal_upper = (min(correct_scores) + max(incorrect_scores)) / 2
            recommendation["suggested_upper_th"] = round(optimal_upper, 2)
            recommendation["current_upper_th"] = config.upper_th
            recommendation["adjustment"] = optimal_upper - config.upper_th

        return {
            "total_queries": len(all_scores),
            "score_range": [min(all_scores), max(all_scores)],
            "avg_max_score": sum(all_scores) / len(all_scores),
            "by_verdict": {
                verdict: {
                    "count": len(scores),
                    "avg_max_score": sum(scores) / len(scores) if scores else 0,
                }
                for verdict, scores in verdict_by_max_score.items()
            },
            "threshold_recommendation": recommendation,
        }


metrics_logger = MetricsLogger()
