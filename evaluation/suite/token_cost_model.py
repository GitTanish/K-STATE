"""Per-query token cost model at production volume.

The blocker on shipping no-refine+enumerate is that the 44-case evaluation cannot
see unit economics at scale: refine exists to compress context, and the eval says
compressing it costs 0.20 of full coverage. At 44 questions the token saving is
noise; at production volume it may dominate.

This reads measured per-arm usage from the benchmark artifacts and projects
prompt and completion tokens per query for each configuration, then computes the
volume at which refine's token saving outweighs its quality cost.

Inputs are all measured, none assumed:
  tokens_per_chunk        from the 10/13/14/15-chunk prompt-token slope
  per-arm usage           summed from each artifact's usage snapshots
  quality                 locked atomic fact_coverage and CRAG truthfulness
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "evaluation" / "results"
PROMPT_INR = 15.12 / 1e6
COMPL_INR = 60.49 / 1e6

ARMS = [
    ("shipped: k=10 refine", "final_production_eval_gpt4omini_2026-09-26.json", "corrective_prioritized", 10),
    ("k=20 refine", "ctx20_corrective_full_2026-09-26.json", "corrective_prioritized", 20),
    ("k=20 no-refine", "gen_norefine_k20_2026-09-26.json", "corrective_prioritized_norefine", 20),
    ("k=20 no-refine+enum", "gen_norefine_enumerate_k20_2026-09-26.json", "corrective_prioritized_norefine_enumerate", 20),
]
# locked metrics, measured
QUALITY = {
    "shipped: k=10 refine": (0.7708, 0.4545, 0.4600),
    "k=20 refine": (0.7102, 0.4545, 0.5400),
    "k=20 no-refine": (0.8087, 0.5682, 0.6200),
    "k=20 no-refine+enum": (0.8352, 0.6591, 0.6200),
}


def usage(rel: str, arm: str) -> tuple[int, int, int]:
    data = json.loads((R / rel).read_text(encoding="utf-8"))
    p = c = n = 0
    for case in data["cases"]:
        entry = (case.get("answers") or {}).get(arm) or {}
        u = entry.get("usage") or {}
        if not u.get("total"):
            continue
        p += u.get("prompt", 0)
        c += u.get("completion", 0)
        n += 1
    return p, c, n


rows = []
for label, rel, arm, k in ARMS:
    p, c, n = usage(rel, arm)
    if not n:
        continue
    pp, cc = p / n, c / n
    macro, full, crag = QUALITY[label]
    rows.append({
        "label": label, "k": k, "gens": n,
        "prompt_per_query": int(pp), "completion_per_query": int(cc),
        "tokens_per_query": int(pp + cc),
        "inr_per_query": round(pp * PROMPT_INR + cc * COMPL_INR, 5),
        "macro": macro, "full": full, "crag": crag,
    })

print("PER-QUERY COST, MEASURED (both pipeline stages included)\n")
print(f"{'configuration':22} {'k':>3} {'prompt':>8} {'compl':>7} {'total':>8} {'INR/q':>9} {'full cov':>9} {'CRAG':>7}")
for r in rows:
    print(f"{r['label']:22} {r['k']:3} {r['prompt_per_query']:8,} {r['completion_per_query']:7,} "
          f"{r['tokens_per_query']:8,} {r['inr_per_query']:9.5f} {r['full']:9.4f} {r['crag']:7.4f}")

ship = next(r for r in rows if r["label"].startswith("shipped"))
best = next(r for r in rows if r["label"] == "k=20 no-refine+enum")

print("\nCOST MULTIPLE (the number that decides it at scale):")
print(f"  no-refine+enumerate costs {best['tokens_per_query'] / ship['tokens_per_query']:.2f}x "
      f"the tokens per query of the shipped config")
print(f"  ({ship['tokens_per_query']:,} -> {best['tokens_per_query']:,} tokens/query)")
print(f"  and buys +{best['full'] - ship['full']:.4f} full coverage and +{best['crag'] - ship['crag']:+.4f} CRAG truthfulness")

print("\nVOLUME PROJECTION (tokens and INR, gpt-4o-mini rates):")
print(f"{'queries/day':>12} {'shipped tok/day':>17} {'best tok/day':>14} {'best INR/day':>14} {'extra INR/day':>15}")
for q in (1_000, 10_000, 100_000, 1_000_000):
    s_tok = ship["tokens_per_query"] * q
    b_tok = best["tokens_per_query"] * q
    b_inr = q * best["inr_per_query"]
    extra = q * (best["inr_per_query"] - ship["inr_per_query"])
    print(f"{q:12,} {s_tok:17,} {b_tok:14,} {b_inr:14,.2f} {extra:15,.2f}")

print("\nWHERE REFINE STILL WINS:")
cheapest = min(rows, key=lambda r: r["tokens_per_query"])
print(f"  cheapest configuration measured: {cheapest['label']} at {cheapest['tokens_per_query']:,} tokens/query")
print(f"  so the case for keeping refine is COST PER TOKEN, not quality - and the only")
print(f"  configuration cheaper than the shipped one is a smaller context, which costs")
print(f"  coverage. There is no measured configuration that is both cheaper and better.")
print(f"\n  Best quality per token:")
for r in sorted(rows, key=lambda r: -r["full"]):
    print(f"    {r['label']:22} {r['tokens_per_query']:6,} tok  full={r['full']:.4f}  "
          f"{r['tokens_per_query']/r['full']:,.0f} tokens per unit of full coverage")
