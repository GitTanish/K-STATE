"""pass@k and pass^k from an append-only calls JSONL.

Answers the question the old reports could not: can the system EVENTUALLY solve
this task, or does it solve it CONSISTENTLY? Those are two different claims and
the gap between them is the whole non-determinism story. A 0.41 pass@10 next to
a 0.18 pass^10 says the gate is unreliable; 0.41 next to 0.40 says the gate is
fine and 0.59 of the suite is unreachable. Same mean, opposite decisions.

Definitions, over N valid trials of one task of which c graded correct:

    pass@k = 1 - C(N-c, k) / C(N, k)     E[at least one of k trials correct]
    pass^k =     C(c,  k) / C(N, k)      E[all k trials correct]

Both are exact expectations over uniformly random size-k subsets of the N trials,
so they are self-checking at the boundaries:

    pass@1 == pass^1 == c/N
    pass@N == 1 iff c > 0        pass^N == 1 iff c == N

"Correct" means the trial's verdict equals that same row's own `truth` label.
Nothing here re-grades: this reads labels a grader has already written down, so
it inherits that grader's validity and no more (AGENTS.md rule 6).

Nothing is defaulted. A row with no verdict, or carrying an operational_failure,
is DROPPED as a trial and counted as dropped; a case with fewer than k valid
trials is SKIPPED at that k and named on stdout. No rate is ever printed without
the denominator it was computed over, and no aggregate is printed without the
class-conditional split beside it (AGENTS.md rules 2 and 3).

Usage:
    .venv/Scripts/python.exe evaluation/suite/passk.py <calls.jsonl>
    .venv/Scripts/python.exe evaluation/suite/passk.py <calls.jsonl> --json
    .venv/Scripts/python.exe evaluation/suite/passk.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

TRUTH_KEYS = ("truth", "label", "expected")


# ----------------------------------------------------------------- primitives

def criterion(c: int, n: int, k: int) -> tuple[float | None, float | None]:
    """(pass@k, pass^k) for one task with c correct out of n valid trials."""
    if k > n:
        return (None, None)
    return (1.0 - math.comb(n - c, k) / math.comb(n, k),
            math.comb(c, k) / math.comb(n, k))


def truth_of(row: dict) -> str | None:
    for key in TRUTH_KEYS:
        if row.get(key) is not None:
            return str(row[key]).strip().upper()
    return None


def verdict_of(row: dict) -> str | None:
    for key in ("verdict", "prediction"):
        if row.get(key) is not None:
            v = str(row[key]).strip().upper()
            return v or None
    return None


def load_rows(path: Path) -> list[dict]:
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{lineno}: unparseable JSONL row: {exc}")
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


# --------------------------------------------------------------------- bucket

def bucket(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Group trials by case. Returns (cases, rows_missing_a_truth_label)."""
    cases: dict[str, dict] = {}
    unlabelled: list[dict] = []
    for row in rows:
        cid = row.get("case_id") or row.get("id") or row.get("case")
        if cid is None:
            raise SystemExit(
                "row has no case identifier. A calls log must key each trial by "
                "`case_id` (aliases: `id`, `case`). Keys found: "
                f"{sorted(row)[:12]}")
        truth = truth_of(row)
        if truth is None:
            unlabelled.append(row)
            continue
        case = cases.setdefault(cid, {
            "case_id": cid, "truth": truth,
            "cls": row.get("class") or truth.lower(),
            "n": 0, "c": 0, "dropped": 0,
        })
        bad = row.get("operational_failure")
        verdict = None if bad else verdict_of(row)
        if verdict is None:
            case["dropped"] += 1
            continue
        case["n"] += 1
        if verdict == truth:
            case["c"] += 1
        if truth_of(row) != case["truth"]:
            raise SystemExit(f"case {cid}: truth label changes between trials")
    if cases and len(unlabelled) == len(rows):
        raise SystemExit(
            f"no row carried a truth label (tried {TRUTH_KEYS}). pass@k compares "
            "verdict against ground truth, so it cannot score a log that does not "
            "ship one. Normalisation belongs in the harness that wrote the log; "
            f"keys found: {sorted(rows[0])[:12]}")
    if cases and unlabelled:
        raise SystemExit(
            f"{len(unlabelled)} of {len(rows)} rows carry no truth label while "
            f"{len(cases)} do. Refusing to score a partially-labelled log, because "
            "the unlabelled rows would silently become denominators of zero.")
    return cases, unlabelled


# ---------------------------------------------------------------------- curve

def curve(cases: dict, ks: list[int]) -> list[dict]:
    classes = sorted({c["cls"] for c in cases.values()})
    groups = {"ALL": list(cases.values())}
    groups.update({cls: [c for c in cases.values() if c["cls"] == cls] for cls in classes})

    rows = []
    for k in ks:
        row = {"k": k, "groups": {}}
        for name, members in groups.items():
            eligible = [c for c in members if c["n"] >= k]
            pk = sum(criterion(c["c"], c["n"], k)[0] for c in eligible) / len(eligible) if eligible else None
            pp = sum(criterion(c["c"], c["n"], k)[1] for c in eligible) / len(eligible) if eligible else None
            row["groups"][name] = {
                "pass_at_k": pk,
                "pass_power_k": pp,
                "n_tasks_scored": len(eligible),
                "n_tasks_skipped": len(members) - len(eligible),
                "skipped_ids": [c["case_id"] for c in members if c["n"] < k],
                "trials_dropped": sum(c["dropped"] for c in members),
            }
        rows.append(row)
    return rows


def report(cases: dict, ks: list[int], unlabelled: list[dict]) -> str:
    n_trials = sum(c["n"] for c in cases.values())
    n_dropped = sum(c["dropped"] for c in cases.values())
    unstable = [c["case_id"] for c in cases.values() if 0 < c["c"] < c["n"]]
    never = [c["case_id"] for c in cases.values() if c["c"] == 0]
    always = [c["case_id"] for c in cases.values() if c["n"] and c["c"] == c["n"]]

    out = [
        f"tasks          : {len(cases)}",
        f"valid trials   : {n_trials}",
        f"dropped trials : {n_dropped}  (no verdict or operational failure; NOT abstentions)",
        f"never correct  : {len(never)}/{len(cases)}",
        f"always correct : {len(always)}/{len(cases)}",
        f"unstable       : {len(unstable)}/{len(cases)}  <- the non-determinism set",
    ]
    if unlabelled:
        out.append(f"WARNING: {len(unlabelled)} row(s) had no truth label and were not scored.")
    if unstable:
        out.append(f"unstable ids   : {', '.join(sorted(unstable))}")
    out.append("")

    classes = sorted({c["cls"] for c in cases.values()})
    header = f"{'k':>3} | " + " | ".join(
        f"{name:^26}" for name in ["ALL"] + classes)
    out += [header, "-" * len(header),
            f"{'':>3} | " + " | ".join(f"{'pass@k':>8}{'pass^k':>9}{'n':>9}" for _ in range(1 + len(classes)))]
    for row in curve(cases, ks):
        cells = []
        for name in ["ALL"] + classes:
            g = row["groups"][name]
            pk = "   n/a " if g["pass_at_k"] is None else f"{g['pass_at_k']:8.4f}"
            pp = "    n/a" if g["pass_power_k"] is None else f"{g['pass_power_k']:9.4f}"
            cells.append(f"{pk}{pp}{g['n_tasks_scored']:4d}/{g['n_tasks_skipped']:<4d}")
        out.append(f"{row['k']:>3} | " + " | ".join(cells))

    skipped = [(r["k"], g["skipped_ids"])
               for r in curve(cases, ks) for name, g in r["groups"].items()
               if name == "ALL" and g["skipped_ids"]]
    if skipped:
        out.append("")
        out.append("skipped at k (fewer than k valid trials) - denominator shrinks, rate is a subset claim:")
        for k, ids in skipped:
            out.append(f"  k={k}: {', '.join(ids)}")
    out.append("")
    out.append("read: pass@k rising while pass^k flat = reachable-but-unreliable; both flat = unreachable;")
    out.append("      the k=1 row is the single-trial rate the production system actually experiences.")
    return "\n".join(out)


# ------------------------------------------------------------------ self-test

def self_test() -> int:
    """Boundary identities + a known task. Fails loudly if the maths is wrong."""
    checks = []

    def eq(label, got, want, tol=1e-12):
        ok = got is not None and abs(got - want) <= tol
        checks.append((label, ok, got, want))

    # c=0 and c=N: pass@k and pass^k must both collapse to the obvious answer.
    for k in (1, 2, 3, 5, 10):
        eq(f"never, k={k}", criterion(0, 10, k)[0], 0.0)
        eq(f"never, k={k}", criterion(0, 10, k)[1], 0.0)
        eq(f"always, k={k}", criterion(10, 10, k)[0], 1.0)
        eq(f"always, k={k}", criterion(10, 10, k)[1], 1.0)
    # k=1 is the plain per-trial rate for any c.
    for c in (0, 1, 3, 7, 10):
        eq(f"c={c} k=1", criterion(c, 10, 1)[0], c / 10)
        eq(f"c={c} k=1", criterion(c, 10, 1)[1], c / 10)
    # k>N is not scoreable, never silently reported as 0.
    checks.append(("k>n is None", criterion(5, 3, 4) == (None, None), criterion(5, 3, 4), (None, None)))
    # a half-correct task over 4 trials, checked against hand arithmetic.
    eq("c=2 n=4 k=2 pass@2", criterion(2, 4, 2)[0], 1 - math.comb(2, 2) / math.comb(4, 2))
    eq("c=2 n=4 k=2 pass^2", criterion(2, 4, 2)[1], math.comb(2, 2) / math.comb(4, 2))

    # end-to-end through bucket()/curve() on a hand-built log.
    rows = []
    for cid, truth, verdicts in [
        ("a", "ANSWERABLE", ["ANSWERABLE"] * 4),        # always right
        ("b", "ANSWERABLE", ["UNANSWERABLE", "ANSWERABLE", "ANSWERABLE", "ANSWERABLE"]),  # 3/4
        ("c", "UNANSWERABLE", ["UNANSWERABLE"] * 4),    # always right
        ("d", "UNANSWERABLE", ["ANSWERABLE"] * 4),      # never right
        ("e", "ANSWERABLE", [None, "ANSWERABLE", None, "ANSWERABLE"]),  # 2 trials + 2 dropped
    ]:
        for i, v in enumerate(verdicts):
            r = {"case_id": cid, "truth": truth, "repeat_index": i}
            if v is None:
                r["operational_failure"] = "no_verdict_marker"
            else:
                r["verdict"] = v
            rows.append(r)
    cases, unl = bucket(rows)
    assert not unl, unl
    got = {c["case_id"]: (c["n"], c["c"]) for c in cases.values()}
    want = {"a": (4, 4), "b": (4, 3), "c": (4, 4), "d": (4, 0), "e": (2, 2)}
    checks.append(("bucket counts", got == want, got, want))

    k4 = curve(cases, [4])[0]["groups"]["ALL"]
    checks.append(("k=4 skips the ragged case", k4["n_tasks_scored"] == 4 and k4["n_tasks_skipped"] == 1
                   and k4["skipped_ids"] == ["e"], (k4["n_tasks_scored"], k4["skipped_ids"]),
                   (4, ["e"])))
    k2 = curve(cases, [2])[0]["groups"]["ALL"]
    eq("k=2 scores all five", float(k2["n_tasks_scored"]), 5.0)
    # b is 3/4: pass@2 = 1 - C(1,2)/C(4,2) = 1.0 ; pass^2 = C(3,2)/C(4,2) = 0.5
    eq("b pass@2", criterion(3, 4, 2)[0], 1.0)
    eq("b pass^2", criterion(3, 4, 2)[1], 0.5)

    failed = [c for c in checks if not c[1]]
    for label, ok, got, want in checks:
        if not ok:
            print(f"FAIL  {label}\n      got  {got}\n      want {want}")
    print(f"self-test: {len(checks) - len(failed)}/{len(checks)} passed")
    return 1 if failed else 0


# ------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("calls", nargs="?", help="append-only .calls.jsonl to score")
    ap.add_argument("--ks", default="", help="comma-separated k values (default 1..max trials)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of the table")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.calls:
        ap.error("give a calls.jsonl, or --self-test")

    cases, unlabelled = bucket(load_rows(Path(args.calls)))
    n_max = max((c["n"] for c in cases.values()), default=0)
    ks = ([int(x) for x in args.ks.split(",") if x.strip()]
          or list(range(1, n_max + 1)))
    ks = sorted({k for k in ks if k >= 1})

    if args.json:
        print(json.dumps({
            "source": args.calls,
            "n_tasks": len(cases),
            "valid_trials": sum(c["n"] for c in cases.values()),
            "dropped_trials": sum(c["dropped"] for c in cases.values()),
            "unlabelled_rows": len(unlabelled),
            "cases": sorted(cases.values(), key=lambda c: c["case_id"]),
            "curve": curve(cases, ks),
        }, ensure_ascii=False, indent=1))
        return 0

    print(report(cases, ks, unlabelled))
    return 0


if __name__ == "__main__":
    sys.exit(main())
