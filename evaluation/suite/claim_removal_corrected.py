"""Claim removal vs refusal — frozen 4o-mini baseline, project's atomic judge.

Per the fixed protocol:
  1. Load gen_norefine_enumerate_k20_2026-09-26.json (gpt-4o-mini), preserving
     its generated answers and refined_context. No regeneration.
  2. Score original AND edited answers with the project's atomic judge
     (atomic_fact_judge.judge_case_arm, k=3, with_context=True, identical
     evidence and settings).
  3. Reproduce the frozen baseline (full 0.6591, unsupported 0.1591) BEFORE
     interpreting any arm. If it does not reproduce, stop.
  4. Arms: original | drop MISSING+CONTRADICTED | drop MISSING+CONTRADICTED+PARTIAL.
  5. Per-case changes for g016, g055, g058, g075, g083.

Two separate questions, reported separately:
  (a) does claim removal help?
  (b) is the sentence-level judge reliable enough to drive deletion?

Run: .venv/Scripts/python.exe evaluation/suite/claim_removal_corrected.py
"""
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
GEN = RESULTS / "gen_norefine_enumerate_k20_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"
K = 3

FROZEN_FULL = 0.6591
FROZEN_UNSUP = 0.1591
# Reproduction tolerance. 1/44 = 0.0227, so a single k=3 mode-vote flip on one
# case is 0.0227. A tighter bound than one case cannot be met by a sampled judge,
# and the earlier 0.02 was tighter than the instrument. 2/44 = 0.0455.
REPRO_TOL = 0.05

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])")


def sentences(answer: str):
    parts = [s.strip() for s in SENT_SPLIT.split(answer) if s.strip()]
    return parts or ([answer.strip()] if answer.strip() else [])


def build_propose_questions(n):
    q = {}
    for i in range(n):
        q[f"claim_{i}"] = {
            "type": "choice",
            "instructions": (
                f"Is sentence {i} supported by the retrieved evidence? Judge only "
                "whether the evidence backs this specific sentence."
            ),
            "criteria": {
                "SUPPORTED": "The evidence states or clearly entails this sentence.",
                "PARTIAL": "The evidence is about this but does not fully back it.",
                "MISSING": "The evidence contains nothing backing this sentence.",
                "CONTRADICTED": "The evidence states the opposite.",
            },
        }
    return q


def main() -> None:
    from jev_adapter import JevClient
    import atomic_fact_judge as afj

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient(model=afj.JUDGE_MODEL)
        return local.c

    questions_by_case, facts_by_case = afj.load_labels()
    gen = json.loads(GEN.read_text(encoding="utf-8"))

    cases = []
    for c in gen["cases"]:
        if c.get("answerability") != "answerable":
            continue
        a = (c.get("answers") or {}).get(ARM) or {}
        ans = a.get("answer") or ""
        ctx = a.get("refined_context") or ""
        if not ans or not ctx:
            continue
        cid = c["case_id"]
        if not facts_by_case.get(cid):
            continue
        cases.append({"cid": cid, "question": a.get("question") or c.get("question", ""),
                      "answer": ans, "context": ctx})

    print(f"frozen cases: {len(cases)}  judge: {afj.JUDGE_MODEL}  k={K}")

    # --- PROPOSE PASS: sentence-level support judgments -----------------------
    def propose(case):
        sents = sentences(case["answer"])
        state = (f"Question: {case['question']}\n\nRetrieved evidence:\n{case['context'][:16000]}\n\n"
                 "Answer sentences:\n" + "\n".join(f"[{i}] {s}" for i, s in enumerate(sents)))
        verdicts = {}
        try:
            r = client().call(state=state, questions=build_propose_questions(len(sents)))
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            for i in range(len(sents)):
                v = raw.get(f"claim_{i}", {})
                verdicts[i] = v.get("choice") if isinstance(v, dict) else None
        except Exception as e:
            print(f"    propose failed {case['cid']}: {type(e).__name__}")
            verdicts = {i: None for i in range(len(sents))}
        return case["cid"], sents, verdicts

    print("proposing sentence-level removals...")
    with ThreadPoolExecutor(max_workers=3) as pool:
        proposals = list(pool.map(propose, cases))

    sent_map = {cid: (sents, verd) for cid, sents, verd in proposals}

    def edit(cid, drop_partial):
        sents, verd = sent_map[cid]
        keep = []
        for i, s in enumerate(sents):
            v = verd.get(i)
            if v in ("MISSING", "CONTRADICTED"):
                continue
            if drop_partial and v == "PARTIAL":
                continue
            keep.append(s)
        return " ".join(keep).strip()

    # --- CERTIFY PASS: the project's atomic judge, identical settings ---------
    def certify(row, text):
        """Score one answer version with the project's atomic judge."""
        cid = row["cid"]
        facts = facts_by_case.get(cid) or []
        if not facts or not text:
            return None
        try:
            out = afj.judge_case_arm(
                cid, "arm", text, [], row["question"], facts, K, row["context"][:afj.MAX_CONTEXT_CHARS]
            )
        except Exception as e:
            print(f"    certify failed {cid}: {type(e).__name__}")
            return None
        return out

    arms = {
        "original": lambda r: r["answer"],
        "drop_missing_contradicted": lambda r: edit(r["cid"], False),
        "drop_including_partial": lambda r: edit(r["cid"], True),
    }

    print("certifying all arms with the project's atomic judge...")
    scores = {name: {} for name in arms}
    for name, fn in arms.items():
        print(f"  arm: {name}")
        for i, row in enumerate(cases):
            cid = row["cid"]
            text = fn(row)
            scores[name][cid] = certify(row, text)
            if (i + 1) % 12 == 0 or i == len(cases) - 1:
                print(f"    {i+1}/{len(cases)}")

    # --- REPRODUCTION CHECK ---------------------------------------------------
    def summarise(name):
        rows = [v for v in scores[name].values() if v is not None]
        n = len(rows)
        if not n:
            return None
        full = sum(1 for r in rows if r.get("full_coverage")) / n
        macro = sum(r["fact_coverage"] for r in rows) / n
        unsup = sum(1 for r in rows if r.get("unsupported_claim") == "yes") / n
        contra = sum(1 for r in rows if r.get("contradicts_context") == "yes") / n
        return {"n": n, "full": round(full, 4), "macro": round(macro, 4),
                "unsup": round(unsup, 4), "contra": round(contra, 4)}

    print()
    print("=" * 78)
    print("REPRODUCTION CHECK — original arm vs frozen baseline")
    print("=" * 78)
    orig = summarise("original")
    if orig is None:
        print("  FAILED: original arm produced no scores")
        return
    print(f"  original arm : full={orig['full']:.4f}  unsup={orig['unsup']:.4f}")
    print(f"  frozen       : full={FROZEN_FULL:.4f}  unsup={FROZEN_UNSUP:.4f}")
    ok_full = abs(orig["full"] - FROZEN_FULL) <= REPRO_TOL
    ok_unsup = abs(orig["unsup"] - FROZEN_UNSUP) <= REPRO_TOL
    print(f"  full coverage reproduced: {ok_full} (|Δ|={abs(orig['full']-FROZEN_FULL):.4f}, tol {REPRO_TOL})")
    print(f"  unsupported reproduced:   {ok_unsup} (|Δ|={abs(orig['unsup']-FROZEN_UNSUP):.4f}, tol {REPRO_TOL})")
    if not (ok_full and ok_unsup):
        print("\n  STOPPING per protocol: the frozen baseline did not reproduce.")
        print("  Investigate the evaluation configuration before interpreting arms.")
        out = RESULTS / "claim_removal_corrected_2026-10-07.json"
        out.write_text(json.dumps({
            "reproduced": False, "original_arm": orig,
            "frozen": {"full": FROZEN_FULL, "unsupported": FROZEN_UNSUP},
            "scores": {n: v for n, v in scores.items()},
            "proposals": {cid: {"sentences": s, "verdicts": v} for cid, (s, v) in sent_map.items()},
        }, indent=1), encoding="utf-8")
        print(f"  wrote {out}")
        return

    # --- ARMS ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("ARMS (all scored by the project's atomic judge, k=3, with context)")
    print("=" * 78)
    print(f"  {'arm':30} {'n':>3} {'full':>8} {'macro':>8} {'unsup':>8} {'contra':>8}")
    for name in arms:
        s = summarise(name)
        if s:
            print(f"  {name:30} {s['n']:>3} {s['full']:>8.4f} {s['macro']:>8.4f} "
                  f"{s['unsup']:>8.4f} {s['contra']:>8.4f}")

    base = {cid: v for cid, v in scores["original"].items() if v is not None}

    # --- PER-CASE CHANGES ------------------------------------------------------
    print()
    print("=" * 78)
    print("PER-CASE CHANGES")
    print("=" * 78)
    for name in ("drop_missing_contradicted", "drop_including_partial"):
        changed = 0
        lost = []
        gained = []
        for cid, v in scores[name].items():
            b = base.get(cid)
            if not v or not b:
                continue
            if v.get("fact_coverage") != b.get("fact_coverage"):
                changed += 1
                if v["fact_coverage"] < b["fact_coverage"]:
                    lost.append(cid)
                else:
                    gained.append(cid)
        lost_full = [c for c in lost if base[c].get("full_coverage")]
        print(f"\n  {name}: {changed} cases changed coverage; "
              f"{len(lost)} lost, {len(gained)} gained")
        print(f"    fully-covered answers lost: {len(lost_full)} "
              f"({', '.join(lost_full) if lost_full else 'none'})")

    # --- INSPECTION -------------------------------------------------------------
    print()
    print("=" * 78)
    print("INSPECTION — g016, g055, g058, g075, g083")
    print("=" * 78)
    for cid in ("g016", "g055", "g058", "g075", "g083"):
        if cid not in sent_map:
            continue
        sents, verd = sent_map[cid]
        b = base.get(cid) or {}
        print(f"\n  {cid}")
        print(f"    original : coverage={b.get('fact_coverage')} "
              f"full={b.get('full_coverage')} unsup={b.get('unsupported_claim')} "
              f"contra={b.get('contradicts_context')}")
        counts = {}
        for v in verd.values():
            counts[v] = counts.get(v, 0) + 1
        print(f"    sentence verdicts: {counts}")
        for i, v in verd.items():
            if v in ("MISSING", "CONTRADICTED"):
                print(f"      [{i}] {v}: {sents[i][:100]}")
        for name in ("drop_missing_contradicted", "drop_including_partial"):
            v = scores[name].get(cid)
            if v:
                print(f"    {name:26} coverage={v.get('fact_coverage')} "
                      f"full={v.get('full_coverage')} unsup={v.get('unsupported_claim')}")

    # --- THE TWO SEPARATE QUESTIONS --------------------------------------------
    print()
    print("=" * 78)
    print("TWO SEPARATE QUESTIONS")
    print("=" * 78)
    o = summarise("original")
    a1 = summarise("drop_missing_contradicted")
    a2 = summarise("drop_including_partial")
    if o and a1:
        print(f"\n  (a) Does claim removal help?")
        print(f"      unsupported: {o['unsup']:.4f} -> {a1['unsup']:.4f} -> {a2['unsup']:.4f}")
        print(f"      full coverage: {o['full']:.4f} -> {a1['full']:.4f} -> {a2['full']:.4f}")
        helps = a1["unsup"] < o["unsup"]
        print(f"      verdict: {'YES' if helps else 'NO'} — removal does not reduce the "
              f"unsupported rate" if not helps else "      verdict: YES")

        print(f"\n  (b) Is the sentence-level judge reliable enough to drive deletion?")
        # Reliability signal: sentences it judges MISSING that the atomic judge
        # nevertheless credits as conveyed facts.
        suspect = 0
        for cid, (sents, verd) in sent_map.items():
            judged_missing = [i for i, v in verd.items() if v in ("MISSING", "CONTRADICTED")]
            if not judged_missing or cid not in base:
                continue
            if base[cid].get("full_coverage"):
                suspect += 1
        print(f"      cases with MISSING/CONTRADICTED sentences yet FULL coverage "
              f"on the project's judge: {suspect}")
        print(f"      (these are cases where the sentence judge wanted to delete "
              f"content the project judge credits as fully covering)")
        for cid, (sents, verd) in sent_map.items():
            jm = [i for i, v in verd.items() if v in ("MISSING", "CONTRADICTED")]
            if jm and cid in base and base[cid].get("full_coverage"):
                print(f"        {cid}: {len(jm)} sentence(s) judged unverifiable, "
                      f"but the atomic judge says full coverage")

    out = RESULTS / "claim_removal_corrected_2026-10-07.json"
    out.write_text(json.dumps({
        "reproduced": True,
        "judge": afj.JUDGE_MODEL, "k": K,
        "frozen": {"full": FROZEN_FULL, "unsupported": FROZEN_UNSUP},
        "original_arm": summarise("original"),
        "arms": {n: summarise(n) for n in arms},
        "scores": {n: v for n, v in scores.items()},
        "proposals": {cid: {"sentences": s, "verdicts": v} for cid, (s, v) in sent_map.items()},
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
