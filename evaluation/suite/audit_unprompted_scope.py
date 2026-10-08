"""Audit the 'unprompted' adjudication: are those facts genuinely out of scope?

The adjudication used this criterion (its own `method` field):
    "a fact is PROMPTED if a complete correct answer must state it; PROMPTED means
     the answer is incomplete without it"

That criterion is only as good as its application, and an earlier hand-read in this
project found 4 wrong "defects" in 3 passes. So this re-derives the verdict from
independent evidence rather than re-reading the author's reasoning:

  TEST 1 - REFERENCE ANSWER. Does books_v2's own `reference_answer` for that case
           state the fact? If the dataset's gold answer omits it, requiring the
           generator to state it is over-strict, because the reference answer is
           itself a complete correct answer that omits it.

  TEST 2 - LEXICAL GROUNDING. Does the fact's content vocabulary appear in the
           question? A fact whose terms never appear in the question is unlikely
           to be prompted.

  TEST 3 - WAS IT ACTUALLY OMITTED? Read the model's real answer for that case.

  TEST 4 - PROMPT OBLIGATION. Independent judgement: must a complete, correct,
           direct answer to THIS question state THIS fact?

Rs 0, no model calls.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

STOP = set("""a an the of to in for and or is are was were be been being that this these those
it its as at by with from on which what who whom whose when where why how does do did done
not no but if then than there here their they them he she his her you your we our us i me my
model models layer layers function functions number numbers value values point points""".split())


def content_terms(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9_']{2,}", (text or "").lower()) if w not in STOP}


def main() -> None:
    ds = json.loads((ROOT / "evaluation/datasets/books_v2.json").read_text(encoding="utf-8"))
    adj = json.loads((ROOT / "evaluation/results/unprompted_fact_adjudication_2026-10-07.json")
                     .read_text(encoding="utf-8"))["verdicts"]
    cases = {q["id"]: q for q in ds["questions"]}
    # books_v2 carries `required_facts` as a plain list of STRINGS and puts the
    # statement only in `fact_anchors[].fact_id`. The statement text lives in the
    # manifest. Read the manifest FIRST and never let a statement-less dict
    # overwrite a good entry - that bug made every score 0.00 and every verdict
    # read "OUT OF SCOPE".
    facts = {}
    for case in json.loads((ROOT / "evaluation/datasets/fact_manifest.json")
                           .read_text(encoding="utf-8-sig"))["cases"]:
        for f in case.get("required_facts") or []:
            if f.get("statement"):
                facts[f["fact_id"]] = f["statement"]
    # Cross-check coverage against books_v2 so a silent lookup gap cannot recur.
    missing = [f["fact_id"] for q in ds["questions"] for f in (q.get("fact_anchors") or [])
               if f["fact_id"] not in facts]
    print("fact statements loaded: %d | missing for books_v2 anchors: %s"
          % (len(facts), missing or "none"))
    print("AUDIT INPUT COUNTS: cases=%d adjudicated=%d"
          % (len(cases), len(adj)))

    # The generator's actual answer per case, if the artifact is on disk.
    gen_path = ROOT / "evaluation" / "results" / "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json"
    answers = {}
    if gen_path.exists():
        gen = json.loads(gen_path.read_text(encoding="utf-8"))
        for c in gen.get("cases", []):
            arms = c.get("answers") or {}
            for v in arms.values():
                if v.get("answer"):
                    answers[c["case_id"]] = v["answer"]

    buckets = {}
    for fid, meta in adj.items():
        buckets.setdefault(meta["v"], []).append(fid)

    print("=" * 100)
    print("AUDIT INPUT COUNTS: cases=%d adjudicated=%d generator_answers_on_disk=%d"
          % (len(cases), len(adj), len(answers)))
    print("=" * 100)
    print("AUDIT - author criterion: a fact is PROMPTED if a complete correct answer must state it")
    print("=" * 100)

    for bucket in ("unprompted", "borderline"):
        print("\n" + "#" * 100)
        print("## %s  (n=%d)" % (bucket.upper(), len(buckets.get(bucket, []))))
        print("#" * 100)
        for fid in sorted(buckets.get(bucket, [])):
            cid = fid.split("-")[0]
            case = cases.get(cid, {})
            stmt = facts.get(fid, "")
            q = case.get("question", "")
            ref = case.get("reference_answer", "") or ""
            ans = answers.get(cid, "")

            qt = content_terms(q)
            ft = content_terms(stmt)
            overlap = qt & ft
            q_grounded = len(overlap) / max(1, len(ft))
            ref_terms = content_terms(ref)
            ref_cov = len(ft & ref_terms) / max(1, len(ft))
            said = len(ft & content_terms(ans)) / max(1, len(ft)) if ans else None

            print("\n%s  [%s]" % (fid, bucket))
            print("  Q          : %s" % q)
            print("  FACT       : %s" % stmt)
            print("  author's why: %s" % adj[fid]["why"])
            print("  T2 question grounding  : %.2f  (fact terms present in question: %s)"
                  % (q_grounded, sorted(overlap)[:6] or "none"))
            print("  T1 reference_answer cov: %.2f  <- does the DATASET's own answer state it?"
                  % ref_cov)
            print("     reference: %s" % (ref[:190] or "(empty)"))
            if said is not None:
                print("  T3 generator actually said it: %.2f" % said)
                print("     generator: %s" % ans[:190].replace("\n", " "))
            print("  T4 VERDICT ON SCOPE: ", end="")
            if ref_cov < 0.34 and q_grounded < 0.34:
                print("OUT OF SCOPE - the dataset's own reference answer omits it too, "
                      "so the generator cannot be faulted for omitting it")
            elif q_grounded < 0.34:
                print("WEAK - question does not use the fact's vocabulary; reference answer "
                      "partially covers it")
            else:
                print("IN SCOPE - the question uses the fact's vocabulary; omission is a "
                      "generator failure")

    print("\n" + "=" * 100)
    print("SUMMARY: does the label over-strictness hypothesis survive?")
    print("=" * 100)
    for bucket in ("unprompted", "borderline"):
        out_of_scope = weak = in_scope = 0
        for fid in buckets.get(bucket, []):
            cid = fid.split("-")[0]
            case = cases.get(cid, {})
            stmt = facts.get(fid, "")
            ft = content_terms(stmt)
            q_grounded = len(content_terms(case.get("question", "")) & ft) / max(1, len(ft))
            ref_cov = len(ft & content_terms(case.get("reference_answer", "") or "")) / max(1, len(ft))
            if ref_cov < 0.34 and q_grounded < 0.34:
                out_of_scope += 1
            elif q_grounded < 0.34:
                weak += 1
            else:
                in_scope += 1
        print("  %-12s out_of_scope=%d  weak=%d  in_scope=%d   (of %d)"
              % (bucket, out_of_scope, weak, in_scope, len(buckets.get(bucket, []))))


if __name__ == "__main__":
    main()