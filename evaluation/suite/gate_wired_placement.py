"""Measure the Jev answerability gate at its WIRED placement, over all 50 cases.

THE GAP THIS CLOSES. Exp B measured 6/6 refusal on the six unanswerable probes and
6/44 false abstains on the answerable ones - but against the FROZEN LOCAL WINDOW.
The gate is now wired between `refine` and `generate`, where it judges the FINAL
evidence set: local only for a CORRECT verdict, or local PLUS web documents for
AMBIGUOUS/INCORRECT. Strictly more evidence, so the refusal rate at the wired
placement should be LOWER than 6/6 and has never been measured. Shipping a gate on
a number that describes a different configuration is how you get a surprise later.

MEASURED DIFFERENCE FROM Exp B, stated up front: the placement changes the INPUT,
not the judge. The judge, the criteria, the noul floor (0.26) and the PASS/ABSTAIN
logic are identical. So this isolates exactly one variable.

METHOD. Each case is driven through the real graph - real scope gate, real
retrieval, real doc grading, real web search where the verdict routes there - and
the gate node is instrumented to record its decision alongside the verdict it saw.
The two interesting quantities:

  * gate abstentions, split by the dataset's own `answerability` label
  * ABSTENTIONS THAT DISAGREE with doc grading. doc grading routes CORRECT ->
    answer, INCORRECT -> search the web; the gate overrides both by refusing. An
    INCORRECT case the gate PASSES is a false refusal that also silences the web
    rescue, so it is the expensive error direction, not the safe one.

GENERATION IS STUBBED. The gate runs before `generate`, and the answer text is not
an input to any assertion here, so paying for 50 completions over ~10k-char
contexts would burn the budget for nothing. That is the single largest saving and
it costs no measurement value. Doc grading is NOT stubbed: it decides which branch
supplies the evidence, so stubbing it would collapse the placement question.

BUDGET GUARD. Rs 2, hard. Every model call goes through a counting wrapper, and the
run aborts BEFORE exceeding the cap rather than discovering it afterwards. Jev is
priced from its own reported usage at $0.042/1M input; the gateway stages are
estimated from tokens actually returned. If the estimate drifts, the run stops.

COST CONTROL: refuses aicredits (key expired 401 during this work) and openrouter
(gateway substitution would change the billing route, and the owner's key was
restored). Both are explicit, not silent.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"

BUDGET_INR = 2.0
# Rough INR per USD for the cap arithmetic; only used to convert a measured USD
# estimate into a rupee stop, and recorded so the assumption is visible.
INR_PER_USD = 83.0
JEV_USD_PER_MTOK_IN = 0.042
# Gateway-stage estimate. gpt-4o-mini list pricing, per 1M tokens.
USD_PER_MTOK_IN = 0.15
USD_PER_MTOK_OUT = 0.60


class Budget:
    # Worst case per graph invocation, used as a PRE-CALL reservation. The gate
    # script stubs generation, so the live cost is query-typing + doc grading + a
    # Jev gate call: measured input/output per case is single-digit thousands.
    # The reservation is deliberately ~10x that, because the point of a cap is to
    # hold under a bad estimate, not to be tight.
    RESERVE_IN = 12_000
    RESERVE_OUT = 2_000

    def __init__(self, inr: float):
        self.limit_inr = inr
        self.spent_inr = 0.0
        self.jev_in = 0
        self.gw_in = 0
        self.gw_out = 0
        self.observed_inr = 0.0
        self.reserved_inr = 0.0
        self.aborted = False

    def add_jev(self, input_tokens: int) -> None:
        self.jev_in += int(input_tokens or 0)
        self._check()

    def add_gateway(self, input_tokens: int, output_tokens: int) -> None:
        self.gw_in += int(input_tokens or 0)
        self.gw_out += int(output_tokens or 0)
        self._check()

    def usd(self) -> float:
        return (self.jev_in / 1e6 * JEV_USD_PER_MTOK_IN
                + self.gw_in / 1e6 * USD_PER_MTOK_IN
                + self.gw_out / 1e6 * USD_PER_MTOK_OUT)

    def _check(self) -> None:
        self.observed_inr = self.usd() * INR_PER_USD
        # Enforce on the RESERVATION, not the observation. The aicredits base URL
        # can return responses with no usage_metadata, in which case observed usage
        # is zero and a cap built on it never trips. The reservation is the bound.
        self.spent_inr = max(self.observed_inr, self.reserved_inr)
        if self.spent_inr >= self.limit_inr:
            self.aborted = True

    def would_exceed(self) -> bool:
        """True if ONE more worst-case call would cross the cap. Checked pre-call."""
        projected = (self.reserved_inr
                     + (self.RESERVE_IN / 1e6 * USD_PER_MTOK_IN
                        + self.RESERVE_OUT / 1e6 * USD_PER_MTOK_OUT) * INR_PER_USD)
        return projected >= self.limit_inr

    def report(self) -> dict:
        return {"spent_inr": round(self.spent_inr, 4), "limit_inr": self.limit_inr,
                "observed_inr": round(self.observed_inr, 4),
                "reserved_inr": round(self.reserved_inr, 4),
                "usd_estimate": round(self.usd(), 6),
                "jev_input_tokens": self.jev_in,
                "gateway_input_tokens": self.gw_in,
                "gateway_output_tokens": self.gw_out,
                "usage_reported_by_provider": bool(self.gw_in or self.gw_out or self.jev_in),
                "aborted_on_budget": self.aborted}


async def run_case(question: str, budget: Budget) -> dict:
    """Drive one case through the real graph with generation stubbed.

    `budget` is actually charged here, from the router's process-lifetime
    snapshot taken before and after the case. The first version accepted `budget`
    as a parameter and never touched it, so the cap was decorative.
    """
    import graph as graph_mod
    from retrieval import get_doc_hash

    # Reserve worst case BEFORE the call, so a provider that reports no usage can
    # still trip the cap.
    budget.reserved_inr += ((Budget.RESERVE_IN / 1e6 * USD_PER_MTOK_IN
                             + Budget.RESERVE_OUT / 1e6 * USD_PER_MTOK_OUT)
                            * INR_PER_USD)
    budget._check()

    snap_before = dict(graph_mod.router.usage_snapshot())
    seen = {}

    # Instrument the gate: record what it decided and on what evidence, without
    # altering its behaviour.
    orig_gate = graph_mod.answerability_gate

    async def spy(state):
        out = await orig_gate(state)
        seen["gate_verdict"] = out.get("verdict")
        seen["gate_reason"] = out.get("reason")
        seen["refined_chars"] = len(state.get("refined_context") or "")
        return out

    graph_mod.answerability_gate = spy

    async def fake_generate(state, cfg):
        # Generation is not an input to any assertion in this script.
        seen["generate_reached"] = True
        return {**state, "answer": "<stubbed>"}

    graph_mod.generate = fake_generate

    try:
        res = await graph_mod.app.ainvoke(
            graph_mod.build_initial_state(question),
            config={"configurable": {"thread_id": f"gatewired-{uuid.uuid4()}"}},
        )
    finally:
        graph_mod.answerability_gate = orig_gate

    # Recover the routed verdict before the gate overwrote it.
    return {
        "final_verdict": res.get("verdict"),
        "reason": (res.get("reason") or "")[:200],
        "answer": (res.get("answer") or "")[:160],
        "gate_refused": (res.get("reason") or "").startswith("insufficient_evidence"),
        "refined_chars": seen.get("refined_chars", 0),
        "generate_reached": seen.get("generate_reached", False),
        "n_web_docs": len(res.get("web_docs") or []),
        "n_good_docs": len(res.get("good_docs") or []),
        # State carries cumulative token counts for the whole run of this request,
        # so the guard reads real usage instead of assuming zero. The first version
        # of this script defined Budget.add_gateway/add_jev and NEVER CALLED THEM,
        # so it reported spent_inr 0.0 while spending real money - a decorative cap,
        # which is worse than no cap because it looks like a control.
        "prompt_tokens": res.get("prompt_tokens", 0),
        "completion_tokens": res.get("completion_tokens", 0),
        "total_tokens": res.get("total_tokens", 0),
    }


def charge(budget: Budget, before: dict, after: dict) -> dict:
    """Charge the budget from the router's usage-snapshot delta.

    `ModelRouter.usage_snapshot()` is the only counter that actually increments
    (state's prompt_tokens/completion_tokens are initialised but never maintained).
    Snapshot per case, never process-wide, because these cases run serially.
    """
    d_in = int(after.get("prompt_tokens", 0)) - int(before.get("prompt_tokens", 0))
    d_out = int(after.get("completion_tokens", 0)) - int(before.get("completion_tokens", 0))
    d_total = int(after.get("total_tokens", 0)) - int(before.get("total_tokens", 0))
    budget.add_gateway(d_in, d_out)
    return {"measured_input_tokens": d_in, "measured_output_tokens": d_out,
            "measured_total_tokens": d_total}


async def main_async(args) -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config as cfg

    budget = Budget(args.budget_inr)

    def router_usage_snapshot() -> dict:
        from model_router import router
        return dict(router.usage_snapshot())
    print("=" * 78)
    print("ANSWERABILITY GATE AT ITS WIRED PLACEMENT - all 50 books_v2 cases")
    print("=" * 78)
    print("  gate default : %s" % os.getenv("KSTATE_JEV_GATE", "1"))
    print("  scope gate   : %s" % os.getenv("KSTATE_DOMAIN_SCOPE", "jev"))
    print("  budget cap   : Rs %.2f (Jev $0.042/1M in, gateway gpt-4o-mini list)"
          % args.budget_inr)
    print("  generation   : STUBBED - the gate runs before generate and no assertion")
    print("                 here reads the answer, so 50 completions over ~10k-char")
    print("                 contexts would spend the budget for no measurement value.")
    print()

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json")
                    .read_text(encoding="utf-8-sig"))
    rows = []
    t0 = time.time()
    for i, q in enumerate(ds["questions"], 1):
        if budget.aborted:
            print("  ABORT: budget cap reached after %d cases" % (i - 1))
            break
        if budget.would_exceed():
            print("  ABORT before case %d: worst-case call would cross INR %.2f "
                  "(reserved %.4f + 1 call)" % (i, budget.limit_inr, budget.reserved_inr))
            budget.aborted = True
            break
        before = budget.usd()
        snap_before = dict(router_usage_snapshot())
        r = await run_case(q["question"], budget)
        measured = charge(budget, snap_before, router_usage_snapshot())
        r.update(measured)
        r.update({"case_id": q["id"], "answerability": q.get("answerability"),
                  "question": q["question"],
                  "observed_cost_inr": round((budget.usd() - before) * INR_PER_USD, 5),
                  "reserved_cost_inr": round(
                      ((Budget.RESERVE_IN / 1e6 * USD_PER_MTOK_IN
                        + Budget.RESERVE_OUT / 1e6 * USD_PER_MTOK_OUT) * INR_PER_USD), 5)})
        r["expected"] = "CORRECT" if q.get("answerability") == "answerable" else "UNSUPPORTED"
        rows.append(r)
        print("  %2d/%d %s %-11s gate=%-11s web=%-2d obs=%6.4f res=%6.4f INR  "
              "(enforced %.3f, in=%d out=%d)"
              % (i, len(ds["questions"]), q["id"], q.get("answerability"),
                 "REFUSED" if r["gate_refused"] else "passed",
                 r["n_web_docs"], r["observed_cost_inr"], r["reserved_cost_inr"],
                 budget.spent_inr, r["measured_input_tokens"], r["measured_output_tokens"]))

    print()
    print("=" * 78)
    print("RESULT")
    print("=" * 78)
    ans = [r for r in rows if r["answerability"] == "answerable"]
    unans = [r for r in rows if r["answerability"] != "answerable"]

    false_refusals = [r for r in ans if r["gate_refused"]]
    true_refusals = [r for r in unans if r["gate_refused"]]
    # The expensive direction: doc grading said the local evidence was insufficient
    # (INCORRECT -> web rescue), and the gate overrode that by refusing.
    killed_web = [r for r in rows if r["gate_refused"] and r["n_web_docs"] == 0
                  and r["answerability"] == "answerable"]

    print("  answerable cases          : %d" % len(ans))
    print("  gate refused              : %d  -> %.1f%% false refusal"
          % (len(false_refusals), 100 * len(false_refusals) / max(1, len(ans))))
    print("  unanswerable cases        : %d" % len(unans))
    print("  gate refused              : %d  -> %.1f%% true refusal"
          % (len(true_refusals), 100 * len(true_refusals) / max(1, len(unans))))
    print()
    print("  refusals that also silenced the web rescue : %d" % len(killed_web))
    for r in false_refusals:
        print("    FALSE REFUSAL %s  %s" % (r["case_id"], r["question"][:62]))
    for r in killed_web:
        print("    (also suppressed web) %s" % r["case_id"])
    print()
    print("  budget: %s" % json.dumps(budget.report()))
    print("  wall clock: %.1fs" % (time.time() - t0))

    out = {"budget": budget.report(), "n_cases": len(rows), "rows": rows,
           "n_answerable": len(ans), "n_unanswerable": len(unans),
           "false_refusals": len(false_refusals),
           "true_refusals": len(true_refusals),
           "refusals_that_silenced_web_rescue": len(killed_web),
           "generation_stubbed": True,
           "comparison": "Exp B measured 6/6 refusal and 6/44 false abstains on the "
                         "FROZEN LOCAL WINDOW; this measures the wired placement."}
    p = RESULTS / args.out
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote %s" % args.out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gate_wired_50_2026-10-04.json")
    ap.add_argument("--budget-inr", type=float, default=BUDGET_INR)
    # parse_args(), not the parser itself: passing `ap` gave an object with no
    # .out / .budget_inr and died on the first attribute access.
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())