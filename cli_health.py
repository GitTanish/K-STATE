import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evaluation.experience_store import metrics_logger
from tests.golden_set import GoldenSet


console = Console()


def render_verdict_table(dist):
    total = sum(dist.values())
    verdict_table = Table(title="Verdict Distribution (Last 7 days)")
    verdict_table.add_column("Verdict", style="cyan")
    verdict_table.add_column("Count", style="white")
    verdict_table.add_column("Rate", style="yellow")
    verdict_table.add_column("Status", style="green")

    for verdict in ["CORRECT", "AMBIGUOUS", "INCORRECT"]:
        count = dist.get(verdict, 0)
        rate = count / total if total > 0 else 0

        if verdict == "CORRECT" and rate < 0.5:
            status = "Below target"
        elif verdict == "INCORRECT" and rate > 0.3:
            status = "Above threshold"
        else:
            status = "OK"

        verdict_table.add_row(verdict, str(count), f"{rate:.1%}", status)

    console.print(verdict_table)


def render_recommendations(health):
    if health.get("recommendations"):
        rec_table = Table(title="Recommendations")
        rec_table.add_column("Issue", style="yellow")
        for rec in health["recommendations"]:
            rec_table.add_row(rec)
        console.print(rec_table)
    else:
        console.print("All systems healthy")


def run_golden_set():
    golden = GoldenSet()
    summary = golden.run()

    console.print("\nGolden Set Results:")
    console.print(f"  Pass Rate: {summary['pass_rate']:.1%}")
    console.print(f"  Passed: {summary['passed']}/{summary['total']}")

    if summary["failed"] > 0:
        console.print("\nFailed queries:")
        for r in summary["results"]:
            if not r.get("match") and not r.get("skipped"):
                console.print(f"  - {r['question'][:60]}...")
                console.print(f"    Expected: {r['expected']}, Got: {r['actual']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-golden", action="store_true")
    args = parser.parse_args()

    console.print(Panel.fit("CRAG Health Check", border_style="cyan"))

    dist = metrics_logger.get_verdict_distribution(hours=168)
    render_verdict_table(dist)

    health = metrics_logger.get_health_check()
    render_recommendations(health)

    if args.run_golden:
        run_golden_set()


if __name__ == "__main__":
    main()
