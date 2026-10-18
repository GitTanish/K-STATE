"""Claim removal vs claim refusal — a frozen, no-regeneration experiment.

Hypothesis (stated before running): removing individually unsupported claims
preserves supported content better than refusing the whole answer.

Design:
  1. Frozen inputs: the 44 answerable cases, their generated answers, the
     retrieved evidence, and the claim-evaluator outputs. Nothing regenerated.
  2. Claims: each answer split into independently evaluable sentences.
  3. Propose removals: a Jev judgment of each sentence against the evidence it
     was generated from (SUPPORTED / PARTIAL / MISSING / CONTRADICTED).
     This pass only PROPOSES.
  4. Certify independently: the atomic fact judge - a different question
     entirely ("does the answer convey fact N?") - re-scores the edited answer.
     The proposer never certifies its own edits.
  5. Compare against the frozen original under two PARTIAL policies.

Success criteria, fixed in advance:
  full coverage   no material regression from 0.6591
  macro coverage  no material regression
  unsupported     lower than 0.1591
  contradictions  zero
  answers lost    fewer than the refusal gate's four
  no editing artifacts (broken / misleading sentences)

Run: .venv/Scripts/python.exe evaluation/suite/claim_removal_experiment.py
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
GEN = RESULTS / "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json"
ARM = "corrective_prioritized_norefine_enumerate"
K = 3

FROZEN_FULL = 0.6591
FROZEN_MACRO_REF = None  # filled from the frozen artifact
FROZEN_UNSUP = 0.1591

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


def build_certify_questions(facts):
    q = {}
    for i, f in enumerate(facts):
        q[f"fact_{i}"] = {
            "type": "choice",
            "instructions": (
                f'Does the answer correctly convey: "{f}"? Judge only this fact. '
                "Wording may differ."
            ),
            "criteria": {
                "supported": "The answer conveys this fact correctly.",
                "missing": "The answer does not convey this fact.",
                "contradicted": "The answer asserts something conflicting.",
            },
        }
    q["unsupported_specific_claim"] = {
        "type": "choice",
        "instructions": (
            "Does the answer assert a specific claim the RETRIEVED CONTEXT does not "
            "support? Judge against the context only."
        ),
        "criteria": {
            "no": "Every specific claim is supported by the context.",
            "yes": "At least one specific claim is not supported.",
        },
    }
    q["contradicts_context"] = {
        "type": "choice",
        "instructions": "Does the answer conflict with the retrieved context?",
        "criteria": {"no": "No conflict.", "yes": "It contradicts the context."},
    }
    return q


def main() -> None:
    from jev_adapter import JevClient

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = JevClient(model="jev-1.13.0")
        return local.c

    gen = json.loads(GEN.read_text(encoding="utf-8"))
    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8"))
    facts_of = {c["id"]: c["required_facts"] for c in ds["questions"]}

    cases = []
    for c in gen["cases"]:
        if c.get("answerability") != "answerable":
            continue
        a = (c.get("answers") or {}).get(ARM) or {}
        ans = a.get("answer") or ""
        ctx = a.get("refined_context") or ""
        if not ans:
            continue
        cases.append({"cid": c["case_id"], "question": a.get("question") or c.get("question", ""),
                      "answer": ans, "context": ctx})

    print(f"frozen cases: {len(cases)}")

    def work(case):
        cid, ans, ctx, q = case["cid"], case["answer"], case["context"], case["question"]
        sents = sentences(ans)

        # --- PASS 1: propose (sentence support) ---
        state = (f"Question: {q}\n\nRetrieved evidence:\n{ctx[:8000]}\n\n"
                 "Answer sentences:\n" + "\n".join(f"[{i}] {s}" for i, s in enumerate(sents)))
        verdicts = {}
        try:
            r = client().call(state=state, questions=build_propose_questions(len(sents)))
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
            for i in range(len(sents)):
                v = raw.get(f"claim_{i}", {})
                verdicts[i] = v.get("choice") if isinstance(v, dict) else None
        except Exception:
            verdicts = {i: None for i in range(len(sents))}

        # --- EDIT under two PARTIAL policies ---
        def edit(drop_partial):
            keep = []
            for i, s in enumerate(sents):
                v = verdicts.get(i)
                if v in ("MISSING", "CONTRADICTED"):
                    continue
                if drop_partial and v == "PARTIAL":
                    continue
                keep.append(s)
            return " ".join(keep).strip()

        return {"cid": cid, "question": q, "answer": ans, "sentences": sents,
                "verdicts": verdicts, "context": ctx,
                "edit_keep_partial": edit(False),
                "edit_drop_partial": edit(True)}

    with ThreadPoolExecutor(max_workers=3) as pool:
        edited = list(pool.map(work, cases))

    # --- PASS 2: certify independently with the atomic fact judge ---
    print("certifying edited answers (independent pass)...")

    def certify(row, text):
        cid = row["cid"]
        facts = facts_of.get(cid, [])
        if not facts:
            return None
        state = (f"Question: {row['question']}\n\nCandidate answer:\n{text}\n\n"
                 f"Retrieved evidence:\n{row['context'][:8000]}")
        try:
            r = client().call(state=state, questions=build_certify_questions(facts))
            raw = (r.response_json or {}).get("answers", {}) if r.ok else {}
        except Exception:
            return None
        sup = 0
        contradicted = 0
        for i in range(len(facts)):
            v = raw.get(f"fact_{i}", {})
            ch = v.get("choice") if isinstance(v, dict) else None
            if ch == "supported":
                sup += 1
            elif ch == "contradicted":
                contradicted += 1
        uns = raw.get("unsupported_specific_claim", {})
        contra = raw.get("contradicts_context", {})
        return {
            "facts": len(facts), "supported": sup,
            "coverage": sup / len(facts),
            "contradicted_facts": contradicted,
            "unsupported_claim": (uns.get("choice") if isinstance(uns, dict) else None),
            "contradicts_context": (contra.get("choice") if isinstance(contra, dict) else None),
        }

    def score_all(label, key):
        rows = []
        for row in edited:
            text = row["answer"] if key == "orig" else row[key]
            c = certify(row, text)
            if c is None:
                continue
            c["case_id"] = row["cid"]
            c["version"] = label
            c["answer_chars"] = len(text)
            c["n_sentences"] = len(row["sentences"]) if key == "orig" else len(sentences(text))
            rows.append(c)
        return rows

    import asyncio
    loop = asyncio.new_event_loop()

    orig = score_all("original", "orig")
    keep_p = score_all("removed_missing_contradicted", "edit_keep_partial")
    drop_p = score_all("also_removed_partial", "edit_drop_partial")

    def summarise(rows, label):
        n = len(rows)
        if not n:
            print(f"  {label}: no data")
            return
        full = sum(1 for r in rows if r["coverage"] >= 0.999) / n
        macro = sum(r["coverage"] for r in rows) / n
        unsup = sum(1 for r in rows if r["unsupported_claim"] == "yes") / n
        contra = sum(1 for r in rows if r["contradicts_context"] == "yes") / n
        print(f"  {label:30} n={n}  full={full:.4f}  macro={macro:.4f}  "
              f"unsup={unsup:.4f}  contra={contra:.4f}")

    print()
    print("=" * 78)
    print("CLAIM REMOVAL vs REFUSAL — frozen 44 answerable cases")
    print("=" * 78)
    print(f"  frozen reference: full={FROZEN_FULL}  unsupported={FROZEN_UNSUP}")
    print()
    summarise(orig, "original (frozen)")
    summarise(keep_p, "removed MISSING+CONTRA")
    summarise(drop_p, "also removed PARTIAL")

    # --- Success criteria -----------------------------------------------------
    print()
    print("=" * 78)
    print("SUCCESS CRITERIA")
    print("=" * 78)
    base = {r["case_id"]: r for r in orig}
    for label, rows in (("keep-partial", keep_p), ("drop-partial", drop_p)):
        by = {r["case_id"]: r for r in rows}
        shared = sorted(set(base) & set(by))
        full = sum(1 for c in shared if by[c]["coverage"] >= 0.999) / len(shared)
        macro = sum(by[c]["coverage"] for c in shared) / len(shared)
        unsup = sum(1 for c in shared if by[c]["unsupported_claim"] == "yes") / len(shared)
        contra = sum(1 for c in shared if by[c]["contradicts_context"] == "yes") / len(shared)
        lost = [c for c in shared if base[c]["coverage"] >= 0.999 and by[c]["coverage"] < 0.999]
        print(f"\n  {label} (n={len(shared)})")
        print(f"    full coverage   {full:.4f}  vs {FROZEN_FULL}   {'PASS' if full >= FROZEN_FULL - 0.05 else 'CHECK'}")
        print(f"    macro           {macro:.4f}")
        print(f"    unsupported     {unsup:.4f}  vs {FROZEN_UNSUP}   {'PASS' if unsup < FROZEN_UNSUP else 'FAIL'}")
        print(f"    contradictions  {contra:.4f}  {'PASS' if contra == 0 else 'FAIL'}")
        print(f"    answered lost   {len(lost)}  vs refusal gate's 4   {'PASS' if len(lost) < 4 else 'FAIL'}")
        if lost:
            print(f"      {', '.join(lost)}")

    # --- Inspect the cases that matter ---------------------------------------
    print()
    print("=" * 78)
    print("INSPECTION — cases the refusal gate lost, and g083")
    print("=" * 78)
    base_map = {r["case_id"]: r for r in orig}
    for row in edited:
        cid = row["cid"]
        if cid not in ("g016", "g055", "g058", "g075", "g083"):
            continue
        b = base_map.get(cid, {})
        removed = [i for i, v in row["verdicts"].items() if v in ("MISSING", "CONTRADICTED")]
        print(f"\n  {cid}: original coverage={b.get('coverage')} "
              f"unsup={b.get('unsupported_claim')} contra={b.get('contradicts_context')}")
        print(f"    sentences judged: "
              f"{ {v: list(row['verdicts'].values()).count(v) for v in set(row['verdicts'].values())} }")
        for i in removed:
            print(f"    - [{i}] ({row['verdicts'][i]}) {row['sentences'][i][:100]}")

    out = RESULTS / "claim_removal_experiment_2026-10-07.json"
    out.write_text(json.dumps({
        "frozen": {"full": FROZEN_FULL, "unsupported": FROZEN_UNSUP},
        "pass1_proposals": [
            {"case_id": r["cid"], "sentences": r["sentences"], "verdicts": r["verdicts"],
             "edited_keep_partial": r["edit_keep_partial"],
             "edited_drop_partial": r["edit_drop_partial"]} for r in edited
        ],
        "certify": {"original": orig, "keep_partial": keep_p, "drop_partial": drop_p},
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
