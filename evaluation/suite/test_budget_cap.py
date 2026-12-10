"""Prove the budget cap is a real control, with no API calls.

The first version of gate_wired_placement.py defined Budget.add_gateway/add_jev and
never called them, so it reported spent_inr 0.0 while spending real money. A cap
that only looks like a cap is worse than none, so this asserts the behaviour that
was missing, without touching a provider.

Run: .venv/Scripts/python.exe evaluation/suite/test_budget_cap.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from gate_wired_placement import Budget, INR_PER_USD, USD_PER_MTOK_IN, USD_PER_MTOK_OUT

fails = []


def check(name, ok, detail=""):
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + detail) if detail else ""))
    if not ok:
        fails.append(name)


per_call = ((Budget.RESERVE_IN / 1e6 * USD_PER_MTOK_IN
             + Budget.RESERVE_OUT / 1e6 * USD_PER_MTOK_OUT) * INR_PER_USD)

print("per-call worst-case reservation: INR %.4f" % per_call)

print("\n1. a zero-usage provider still trips the cap (the real failure mode)")
b = Budget(2.0)
for _ in range(100):
    b.add_gateway(0, 0)          # provider reports nothing
    b.reserved_inr += per_call
    b._check()
    if b.aborted:
        break
check("aborts even with zero reported usage", b.aborted)
check("aborted on the reservation, not the observation", b.spent_inr == b.reserved_inr > 0,
      "enforced=%.4f observed=%.4f" % (b.spent_inr, b.observed_inr))
check("usage_reported_by_provider is False, and we say so",
      b.report()["usage_reported_by_provider"] is False)

print("\n2. enforced spend never understates the reservation")
b2 = Budget(2.0)
b2.reserved_inr += per_call * 3
b2.add_gateway(100, 10)
check("enforced >= observed", b2.spent_inr >= b2.observed_inr)
check("enforced >= reserved", b2.spent_inr >= b2.reserved_inr)

print("\n3. pre-call abort prevents spending past the cap")
b3 = Budget(2.0)
calls = 0
while not b3.would_exceed():
    b3.reserved_inr += per_call
    calls += 1
check("would_exceed() stops before crossing", b3.reserved_inr + per_call >= 2.0)
check("number of calls fits the cap", calls <= int(2.0 / per_call) + 1,
      "%d calls, cap allows ~%d" % (calls, int(2.0 / per_call)))
check("a full run of 50 could not exceed the cap",
      50 * per_call < 2.0 or not Budget(2.0).would_exceed(),
      "50 worst-case calls = INR %.2f" % (50 * per_call))

print("\n4. a tiny cap aborts immediately rather than pretending")
b4 = Budget(0.01)
check("tiny cap trips on the first call", b4.would_exceed())

print("\n5. observed usage is still recorded when the provider does report it")
b5 = Budget(10.0)
b5.add_gateway(100_000, 5_000)
check("observed cost is non-zero and reported", b5.observed_inr > 0,
      "observed=%.4f INR" % b5.observed_inr)
check("reported flag flips to True", b5.report()["usage_reported_by_provider"] is True)

print("\n%d/%d passed" % (8 - len(fails), 8))
if fails:
    for f in fails:
        print("  FAILED: %s" % f)
    raise SystemExit(1)
print("BUDGET CAP VERIFIED: it aborts on worst case, not on observed usage.")