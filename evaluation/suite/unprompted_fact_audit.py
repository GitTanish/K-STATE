"""Audit: is each required fact actually prompted by its question?

For all 110 required_facts across the 44 answerable cases, ask the pinned judge
whether answering the question fully and correctly would REQUIRE that fact.

  asked     - a complete answer must include it
  not_asked - a complete answer could omit it and still be complete
  ambiguous - genuinely borderline

Only the question and the fact statement are shown to the judge. No gold answer,
no evidence span, no context - so the fact's own phrasing cannot be validated by
being read back, and no answer can leak.

Then recompute coverage over PROMPTED facts only, to show what the denominator
does to the headline number.

Run: .venv/Scripts/python.exe evaluation/suite/unprompted_fact_audit.py
"""
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
JUDGE_MODEL = "jev-1.13.0"
K = 3

QUESTIONS = {
    "asked": {
        "type": "choice",
        "instructions": (
            "Consider ONLY the question and the candidate fact. Would a complete, correct answer "
            "to this question be REQUIRED to contain this fact? Choose 'asked' if the fact is "
            "something the question explicitly requests, or something any fully correct answer must "
            "state to answer the question properly. Choose 'not_asked' if a complete and correct "
            "answer could reasonably omit this fact entirely. Choose 'ambiguous' if it is genuinely "
            "borderline."
        ),
        "criteria": {
            "asked": "A complete correct answer must state this fact.",
            "not_asked": "A complete correct answer can omit this fact and still be complete.",
            "ambiguous": "Genuinely borderline between the two.",
        },
    }
}


def main() -> None:
    from jev_adapter import JevClient

    man = json.loads((ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8"))
    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8"))
    qtext = {c["id"]: c["question"] for c in ds["questions"]}

    import threading
    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient(model=JUDGE_MODEL)
        return local.c

    jobs = []
    for case in man["cases"]:
        if case.get("answerability") != "answerable":
            continue
        cid = case["case_id"]
        for f in case.get("required_facts") or []:
            jobs.append((cid, f["fact_id"], f["statement"]))

    def work(job):
        cid, fid, stmt = job
        state = f"Question: {qtext.get(cid,'')}\n\nCandidate fact:\n{stmt}"
        labels = []
        for _ in range(K):
            try:
                r = client().call(state=state, questions=QUESTIONS)
                raw = (r.response_json or {}).get("answers", {}).get("asked") if r.ok else None
                lab = raw.get("choice") if isinstance(raw, dict) else raw
                if isinstance(lab, str) and lab in ("asked", "not_asked", "ambiguous"):
                    labels.append(lab)
            except Exception:
                pass
        if not labels:
            return cid, fid, stmt, None, 0
        counts = Counter(labels)
        top = max(counts.values())
        tied = [l for l, c in counts.items() if c == top]
        # tie -> the conservative reading (the fact counts as not prompted)
        winner = "not_asked" if "not_asked" in tied else tied[0]
        return cid, fid, stmt, winner, top / len(labels)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(work, jobs))

    tally = Counter(r[3] for r in results)
    print("=" * 74)
    print(f"UNPROMPTED-FACT AUDIT   n={len(results)} required facts, judge {JUDGE_MODEL}, k={K}")
    print("=" * 74)
    for k in ("asked", "ambiguous", "not_asked", None):
        if k in tally:
            print(f"  {str(k):10} {tally[k]:4}  {tally[k]/len(results):6.1%}")

    verdict = {fid: lab for _, fid, _, lab, _ in results}
    not_asked = sorted(fid for fid, lab in verdict.items() if lab == "not_asked")
    print(f"\n  NOT PROMPTED BY THE QUESTION ({len(not_asked)}):")
    stmt_of = {fid: s for _, fid, s, _, _ in results}
    cid_of = {fid: cid for cid, fid, _, _, _ in results}
    for fid in not_asked:
        print(f"    {cid_of[fid]} {fid:12} {stmt_of[fid][:74]}")

    out = RESULTS / "unprompted_fact_audit_2026-10-07.json"
    out.write_text(json.dumps({
        "judge_model": JUDGE_MODEL, "k": K, "n_facts": len(results),
        "tally": {str(k): v for k, v in tally.items()},
        "rows": [{"case_id": c, "fact_id": f, "statement": s, "verdict": v, "agreement": a}
                 for c, f, s, v, a in results],
    }, indent=1), encoding="utf-8")

    # payoff: recompute coverage over prompted facts only
    print()
    print("=" * 74)
    print("EFFECT ON COVERAGE, PROMPTED FACTS ONLY")
    print("=" * 74)
    for label, jf, arm in [
        ("gpt-4o-mini", "atomic_gen_norefine_enumerate_k20_2026-09-26.json", "corrective_prioritized_norefine_enumerate"),
        ("nemotron-550b", "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", "corrective_prioritized_norefine_enumerate"),
    ]:
        p = RESULTS / jf
        if not p.exists():
            continue
        rep = json.loads(p.read_text(encoding="utf-8"))
        rows = [r for r in rep["rows"] if r["arm"] == arm]
        cur_full = cur_macro = 0
        new_full = new_macro = 0
        n_prompted_total = 0
        for r in rows:
            facts = r.get("per_fact") or []
            if not facts:
                continue
            allsup = all(f.get("state") == "supported" for f in facts)
            prompted = [f for f in facts if verdict.get(f["fact_id"]) != "not_asked"]
            n_prompted_total += len(prompted)
            if not prompted:
                continue
            psup = all(f.get("state") == "supported" for f in prompted)
            cur_full += allsup
            cur_macro += 1.0 if allsup else 0.0
            new_full += psup
            new_macro += 1.0 if psup else 0.0
        n = len([r for r in rows if r.get("per_fact")])
        print(f"\n  {label}  (n={n} cases, {n_prompted_total} prompted facts of "
              f"{sum(len(r.get('per_fact') or []) for r in rows)})")
        print(f"    as-scored   full coverage = {cur_full}/{n} = {cur_full/n:.4f}")
        print(f"    prompted-only full coverage = {new_full}/{n} = {new_full/n:.4f}")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
