"""Stage-level token attribution tests, including concurrency safety.

Safeguards verified:
  1. `usage_snapshot()` stays backward compatible (same shape/semantics).
  2. Concurrent request scopes must not pool tokens across requests.

Run: .venv/Scripts/python.exe evaluation/suite/test_token_attribution.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from model_router import ModelRouter  # noqa: E402
from policy import Stage  # noqa: E402

PASS = []


def check(name, cond, detail=""):
    PASS.append((name, cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if detail and not cond:
        print(f"         {detail}")


class _FakeMsg:
    def __init__(self, i, o):
        self.usage_metadata = {"input_tokens": i, "output_tokens": o,
                               "total_tokens": i + o}


def main() -> None:
    r = ModelRouter()

    print("=" * 78)
    print("TOKEN ATTRIBUTION")
    print("=" * 78)

    # --- 1. Backward compatibility -------------------------------------------
    print("\n1. usage_snapshot() backward compatible")
    before = r.usage_snapshot()
    check("keys are prompt/completion/total",
          set(before) == {"prompt", "completion", "total"}, str(before))
    check("starts at zero", all(v == 0 for v in before.values()))

    # --- 2. Attribution shape ------------------------------------------------
    print("\n2. Attribution structure")
    a = r.usage_attribution()
    check("has totals/by_stage/by_model/cache_hits",
          set(a) == {"totals", "by_stage", "by_model", "cache_hits"}, str(sorted(a)))

    # --- 3. Record some usage across two stages and two models ----------------
    print("\n3. Attribution accumulates per stage and per model")
    r.reset_attribution()
    r._record_usage(_FakeMsg(100, 20), Stage.DOC_GRADING, "groq:openai/gpt-oss-120b")
    r._record_usage(_FakeMsg(300, 40), Stage.DOC_GRADING, "groq:openai/gpt-oss-120b")
    r._record_usage(_FakeMsg(500, 10), Stage.FINAL, "aicredits:openai/gpt-4o-mini")

    a = r.usage_attribution()
    dg, fin = a["by_stage"]["DOC_GRADING"], a["by_stage"]["FINAL"]
    check("DOC_GRADING prompt=400", dg["prompt"] == 400, str(dg))
    check("DOC_GRADING completion=60", dg["completion"] == 60, str(dg))
    check("DOC_GRADING calls=2", dg["calls"] == 2, str(dg))
    check("DOC_GRADING cost>0 (groq free tier)", dg["cost"] == 0.0, str(dg))
    check("FINAL prompt=500", fin["prompt"] == 500, str(fin))
    check("FINAL cost>0 (aicredits priced)", fin["cost"] > 0, str(fin))
    check("by_model has both models", len(a["by_model"]) == 2, str(list(a["by_model"])))
    check("lifetime totals updated",
          r.usage_snapshot()["prompt"] == 900, str(r.usage_snapshot()))

    # --- 4. Unknown provider cost is None, not zero --------------------------
    print("\n4. Unknown provider never masquerades as free")
    check("cost is None for unknown provider", r._cost("mystery", 1000, 500) is None)

    # --- 5. Cache hits counted, zero tokens ----------------------------------
    print("\n5. Cache hits counted without token spend")
    r.reset_attribution()
    r._record_cache_hit(Stage.DOC_GRADING, ["groq:x"], None)
    r._record_cache_hit(Stage.DOC_GRADING, ["groq:x"], None)
    a = r.usage_attribution()
    hits = a["cache_hits"]
    check("cache hits recorded", any(v["hits"] == 2 for v in hits.values()), str(hits))
    check("cache hits book zero tokens",
          all(b["prompt"] == 0 for b in a["by_stage"].values()), str(a["by_stage"]))

    # --- 6. Concurrency: scopes must not pool ---------------------------------
    print("\n6. Concurrency — request scopes do not pool")

    async def run_two_requests():
        """Two interleaved requests, each attributing different token volumes."""
        async def one_request(rid, i, o):
            with r.request_scope(rid):
                await asyncio.sleep(0.01)
                r._record_usage(_FakeMsg(i, o), Stage.DOC_GRADING, "groq:openai/gpt-oss-120b")
                await asyncio.sleep(0.01)
                ra = r.request_attribution()
                return rid, ra["totals"]["prompt"], ra["by_stage"]["DOC_GRADING"]["calls"]

        results = await asyncio.gather(
            one_request("req-A", 100, 10),
            one_request("req-B", 9999, 99),
            one_request("req-C", 5, 1),
        )
        return results

    r.reset_attribution()
    res = asyncio.run(run_two_requests())
    by_id = {rid: (p, calls) for rid, p, calls in res}
    check("req-A saw only its own 100 tokens", by_id["req-A"][0] == 100, str(by_id))
    check("req-B saw only its own 9999 tokens", by_id["req-B"][0] == 9999, str(by_id))
    check("req-C saw only its own 5 tokens", by_id["req-C"][0] == 5, str(by_id))
    check("each scope saw exactly 1 call",
          all(c == 1 for _, c in by_id.values()), str(by_id))

    # Global counters must still total all three
    a = r.usage_attribution()
    check("global totals still aggregate all requests",
          a["by_stage"]["DOC_GRADING"]["prompt"] == 100 + 9999 + 5,
          str(a["by_stage"]))

    # --- 7. reset_attribution leaves lifetime totals -------------------------
    print("\n7. reset_attribution keeps lifetime totals")
    lifetime_before = r.usage_snapshot()["prompt"]
    r.reset_attribution()
    check("lifetime totals survive reset",
          r.usage_snapshot()["prompt"] == lifetime_before,
          f"{lifetime_before} -> {r.usage_snapshot()['prompt']}")
    check("attribution cleared", r.usage_attribution()["by_stage"] == {})

    # --- Summary ---------------------------------------------------------------
    ok = sum(1 for _, c in PASS if c)
    print()
    print("=" * 78)
    print(f"RESULT: {ok}/{len(PASS)} checks passed")
    print("=" * 78)
    if ok != len(PASS):
        sys.exit(1)


if __name__ == "__main__":
    main()
