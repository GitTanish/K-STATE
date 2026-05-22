from datetime import datetime
from pathlib import Path
import json
from typing import Dict, List

from evaluation.experience_store import metrics_logger
from graph import app, build_initial_state


class GoldenSet:
    """Curated test set with expected verdicts and answers."""

    def __init__(self, path: str = "tests/golden_set.json"):
        self.path = Path(path)
        self.queries = self._load()

    def _load(self) -> List[Dict]:
        default_queries = [
            {
                "question": "What is batch normalization?",
                "expected_verdict": "CORRECT",
                "ground_truth": "Batch normalization normalizes layer inputs across the batch dimension",
                "key_phrases": ["batch", "normalization", "internal covariate shift"],
                "source_dependent": True,
                "reason": "Requires PDFs with ML content",
            },
            {
                "question": "What is layer normalization?",
                "expected_verdict": "CORRECT",
                "ground_truth": "Layer normalization normalizes across features for each sample",
                "source_dependent": True,
                "reason": "Requires PDFs with ML content",
            },
            {
                "question": "Explain the attention mechanism in transformers",
                "expected_verdict": "CORRECT",
                "source_dependent": True,
                "reason": "Requires PDFs with transformer content",
            },
            {
                "question": "Books launched in 2025?",
                "expected_verdict": "AMBIGUOUS",
                "acceptable_verdicts": ["AMBIGUOUS", "WEB_SEARCH"],
                "source_dependent": False,
                "reason": "PDFs are from before 2025",
            },
            {
                "question": "What is the latest GPT-5 feature?",
                "expected_verdict": "INCORRECT",
                "source_dependent": False,
                "reason": "Requires future knowledge",
            },
            {
                "question": "Who won the 2026 Super Bowl?",
                "expected_verdict": "INCORRECT",
                "source_dependent": False,
                "reason": "Requires future knowledge",
            },
            {
                "question": "Batch normalization vs layer normalization",
                "expected_verdict": "AMBIGUOUS",
                "ground_truth": "Both are normalization techniques with different behaviors",
                "should_answer": True,
                "source_dependent": True,
                "reason": "Depends on PDF quality",
            },
        ]

        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as handle:
                json.dump(default_queries, handle, indent=2)
            return default_queries

        with open(self.path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _verify_source(self, query: Dict) -> bool:
        if not query.get("source_dependent", True):
            return True

        books_dir = Path("books")
        pdfs = list(books_dir.glob("*.pdf"))
        return bool(pdfs)

    def run(self, verbose: bool = True, delay_seconds: float = 0.0) -> Dict:
        results = []
        skipped = 0

        for q in self.queries:
            start = datetime.now()

            if q.get("source_dependent", True) and not self._verify_source(q):
                results.append(
                    {
                        "question": q["question"],
                        "skipped": True,
                        "reason": q.get("reason", "source-dependent, verify your PDFs"),
                    }
                )
                skipped += 1
                continue

            result = app.invoke(build_initial_state(q["question"]))
            latency = (datetime.now() - start).total_seconds() * 1000

            try:
                metrics_logger.log_query(result, latency_ms=latency)
            except Exception:
                pass

            expected = q["expected_verdict"]
            acceptable = q.get("acceptable_verdicts", [expected])
            verdict_match = result["verdict"] in acceptable

            results.append(
                {
                    "question": q["question"],
                    "expected": q["expected_verdict"],
                    "acceptable": acceptable,
                    "actual": result["verdict"],
                    "match": verdict_match,
                    "answer": result.get("answer", ""),
                    "latency_ms": latency,
                    "skipped": False,
                }
            )

            if verbose:
                status = "OK" if verdict_match else "FAIL"
                print(
                    f"{status} {q['question'][:50]}... -> {result['verdict']} "
                    f"(expected {q['expected_verdict']})"
                )

            if delay_seconds > 0:
                import time
                time.sleep(delay_seconds)

        matches = sum(1 for r in results if not r.get("skipped", False) and r.get("match", False))
        total_run = sum(1 for r in results if not r.get("skipped", False))

        summary = {
            "total": len(results),
            "run": total_run,
            "skipped": skipped,
            "passed": matches,
            "failed": total_run - matches,
            "pass_rate": matches / total_run if total_run > 0 else 0,
            "results": results,
            "timestamp": datetime.now().isoformat(),
        }

        return summary

    def assert_regression(self, threshold: float = 0.8) -> Dict:
        summary = self.run(verbose=False)
        assert summary["pass_rate"] >= threshold, (
            f"Pass rate {summary['pass_rate']:.1%} below threshold {threshold:.1%} "
            f"(ran {summary['run']} queries, skipped {summary['skipped']})"
        )
        return summary
