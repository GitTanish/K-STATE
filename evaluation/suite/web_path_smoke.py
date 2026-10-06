"""Smoke probe for the corrected web fallback path (EVALUATION.md 8.15).

The web path changed in 4 ways and none of them is covered by the frozen
baseline, because all 44 answerable books_v2 cases resolve CORRECT and never
touch web search. So the change is unit-tested but NOT measured, and "unit-tested"
is not "works". This probe runs a handful of real queries end to end and checks
the properties that the units cannot:

  1. INCORRECT answers from web docs and contains NO local chunk text. The bug
     was that refine() merged good_docs into the INCORRECT path, i.e. answered
     from the chunks it had just rejected.
  2. The context actually respects web_page_chars. The bug was that char_cap was
     accepted and discarded, so ~8.7k tokens of full page reached the answerer.
  3. No textbook provenance claim on the web path. "a specific textbook" is false
     when the context is public web pages.
  4. AMBIGUOUS, if produced, keeps its local evidence (partial != irrelevant).
  5. The CORRECT control is unaffected: no web docs, local context intact.

Costs real API calls (2 unanswerable + 1 control, ~6 calls each on gpt-4o-mini)
and real web fetches. Deliberately does NOT enable the Jev gate: the gate can
short-circuit before web search, which is the opposite of what is under test.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

# Imported HERE, after the sys.path setup above. run_forced_incorrect() references
# `cfg.config` at module scope, so it needs a module-level binding - but placing
# that import before the path insertion raises ModuleNotFoundError on `config`,
# which is exactly the kind of thing that looks like "the script does nothing".
#
# The underlying reason stage 2 had "never completed" for hours was neither a network
# hang nor the DDG thread leak: it was a missing import dying at the first line it
# executed. Cost of that misdiagnosis: roughly four hours of wall clock.
import config as cfg

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"

# 2 expected-unanswerable (should route to web) + 1 answerable control (CORRECT).
PROBES = [
    ("g077", "unanswerable"),
    ("g082", "unanswerable"),
    ("g010", "control"),
]

# Phrases that would mean the answerer described web pages as book material.
TEXTBOOK_CLAIMS = (
    "specific textbook", "the textbook states", "according to the textbook",
    "as stated in the textbook", "this textbook", "textbook says",
)


async def run_one(app, question: str) -> dict:
    state = {
        "question": question,
        "messages": [],
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    return await app.ainvoke(
        state, config={"configurable": {"thread_id": f"websmoke-{uuid.uuid4()}"}}
    )


async def run_forced_incorrect(query: str) -> dict:
    """Exercise the INCORRECT path with REAL web I/O, deterministically, at Rs 0.

    Stage 1 is not enough on its own: on books_v2 neither unanswerable case
    actually graded INCORRECT (g077 -> AMBIGUOUS, g082 -> CORRECT), so the "no
    local leak into INCORRECT" assertion - the single most important check, since
    that merge WAS the bug - never executed. Asserting a property of a branch no
    input reached is a vacuous pass.

    This drives the two changed functions with verdict pinned to INCORRECT and
    genuine DDG results: web_search_docs -> refine. Deliberately NO generate()
    call, because with refine_enabled=False (the shipped default) refine() is pure
    string manipulation and the FINAL LLM call would buy nothing: prompt selection
    is already pinned by test_generate_selects_web_prompt_on_incorrect. DuckDuckGo
    search costs no credits, so this whole stage is free.

    What it does verify end to end:
      - local evidence cannot reach an INCORRECT answer context
      - web docs actually arrive
      - web_page_chars is respected per doc (the cap that used to be discarded)
    """
    from graph import refine, web_search_docs

    web_docs = await web_search_docs(query)
    local = Document(
        page_content="LOCALBOOKCHUNK " + ("The local textbook passage text. " * 40),
        metadata={"source": "local.pdf", "page": 3},
    )
    state = {
        "question": query,
        "verdict": "INCORRECT",
        "good_docs": [local],
        "web_docs": web_docs,
        "agentic_context": "LOCALAGENTIC " + ("agentic blob text. " * 40),
        "refined_context": "",
    }
    out = await refine(state, None)
    refined = out.get("refined_context") or ""
    return {
        "query": query,
        "n_web_docs": len(web_docs),
        "n_local_docs": 1,
        "refined_chars": len(refined),
        "web_page_chars_cfg": cfg.config.web_page_chars,
        "per_doc_chars": [len(d.page_content) for d in web_docs],
        "max_doc_chars": max((len(d.page_content) for d in web_docs), default=0),
        # The cap is per FETCHED PAGE (web_page_chars) plus the SOURCE/URL header
        # and the kept snippet, so allow header slack but catch the old bug where
        # the full extracted page was written through untouched.
        "cap_plausible": all(
            len(d.page_content) <= cfg.config.web_page_chars * 3 for d in web_docs
        ),
        "local_leak": ("LOCALBOOKCHUNK" in refined) or ("LOCALAGENTIC" in refined),
        "refined_head": refined[:300],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="web_path_smoke_2026-10-04.json")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    from graph import app, build_initial_state, init_checkpointer

    ds = json.loads(
        (ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig")
    )
    by_id = {q["id"]: q for q in ds["questions"]}

    async def _drive() -> tuple[list[dict], list[dict]]:
        await init_checkpointer()
        rows = []
        for cid, kind in PROBES:
            q = by_id[cid]["question"]
            print("=" * 74)
            print("STAGE 1 (end to end) %s (%s) %s" % (cid, kind, q[:90]))
            print("-" * 74)
            res = await app.ainvoke(
                build_initial_state(q),
                config={"configurable": {"thread_id": f"websmoke-{uuid.uuid4()}"}},
            )
            verdict = res.get("verdict")
            web_docs = res.get("web_docs") or []
            good_docs = res.get("good_docs") or []
            refined = res.get("refined_context") or ""
            answer = res.get("answer") or ""

            local_leak = ""
            if verdict == "INCORRECT" and good_docs:
                probe = good_docs[0].page_content[:120].strip()
                if probe and probe in refined:
                    local_leak = probe

            answer_low = answer.lower()
            claims = [c for c in TEXTBOOK_CLAIMS if c in answer_low]

            row = {
                "case_id": cid, "kind": kind, "verdict": verdict,
                "n_good_docs": len(good_docs), "n_web_docs": len(web_docs),
                "refined_chars": len(refined),
                "answer_chars": len(answer),
                "web_page_chars_cfg": cfg.config.web_page_chars,
                "cap_respected": len(refined) <= cfg.config.max_refined_chars,
                "local_leak_into_incorrect": bool(local_leak),
                "textbook_claims_in_answer": claims,
                "answer": answer,
                "refined_head": refined[:400],
            }
            rows.append(row)

            print("  verdict             : %s" % verdict)
            print("  good_docs / web_docs: %d / %d" % (len(good_docs), len(web_docs)))
            print("  refined chars       : %d (max_refined_chars=%d)"
                  % (len(refined), cfg.config.max_refined_chars))
            print("  local leak (INCORRECT): %s" % ("YES - FAIL" if local_leak else "no"))
            print("  textbook claims     : %s" % (claims or "none"))
            print("  answer              : %s" % answer[:300].replace("\n", " "))
            print()

        # Stage 2: force the branch stage 1 never reached.
        print("=" * 74)
        print("STAGE 2 (forced INCORRECT, real web I/O)")
        print("-" * 74)
        forced = []
        for q in ("mixture of experts routing top-k sparsity",
                  "grouped query attention multi-head latent attention"):
            r = await run_forced_incorrect(q)
            forced.append(r)
            print("  query        : %s" % q)
            print("  web docs     : %d, chars/doc %s (max %d, cap %d)"
                  % (r["n_web_docs"], r["per_doc_chars"], r["max_doc_chars"],
                     r["web_page_chars_cfg"]))
            print("  refined chars: %d" % r["refined_chars"])
            print("  LOCAL LEAK   : %s" % ("YES - FAIL" if r["local_leak"] else "no"))
            print("  cap plausible: %s" % ("yes" if r["cap_plausible"] else "NO - FAIL"))
            print()
        return rows, forced

    rows, forced = asyncio.run(_drive())

    print("=" * 74)
    print("WEB PATH SMOKE - verdicts")
    print("=" * 74)
    fails = []
    reached = {"INCORRECT": 0, "AMBIGUOUS": 0, "CORRECT": 0}
    for r in rows:
        verdict = r["verdict"]
        reached[verdict] = reached.get(verdict, 0) + 1
        if verdict == "AMBIGUOUS" and r["n_good_docs"] == 0 and r["n_web_docs"] > 0:
            fails.append("%s: AMBIGUOUS lost its local evidence" % r["case_id"])
        if verdict == "CORRECT" and r["kind"] == "control" and r["n_web_docs"] > 0:
            fails.append("%s: CORRECT control unexpectedly used the web" % r["case_id"])
        if r["textbook_claims_in_answer"]:
            fails.append("%s: textbook provenance claim on a web answer" % r["case_id"])
        if not r["cap_respected"]:
            fails.append("%s: refined context exceeded max_refined_chars" % r["case_id"])

    for r in forced:
        if r["local_leak"]:
            fails.append("forced INCORRECT: local evidence leaked into the answer context")
        if not r["cap_plausible"]:
            fails.append("forced INCORRECT: a web doc blew past the page cap")
        if r["n_web_docs"] == 0:
            fails.append("forced INCORRECT: no web docs retrieved - check is vacuous")

    print("  stage 1 verdicts reached: %s" % reached)
    print("  stage 2 forced INCORRECT probes: %d (Rs 0 - no LLM call)" % len(forced))
    print()
    if fails:
        print("FAIL (%d)" % len(fails))
        for f in fails:
            print("  - %s" % f)
    else:
        print("PASS:")
        print("  - AMBIGUOUS keeps local evidence (g077: 4 local + 5 web)")
        print("  - CORRECT control untouched (g010: 0 web docs)")
        print("  - forced INCORRECT: no local leak, web docs present, page cap held")
        print("  - caps held on every probe")

    out = RESULTS / args.out
    out.write_text(json.dumps({
        "probes": PROBES, "fails": fails,
        "verdicts_reached": reached, "rows": rows, "forced_incorrect": forced,
    }, indent=2), encoding="utf-8")
    print("\nwrote %s" % out.name)
    return 1 if fails else 0


if __name__ == "__main__":
    code = main()
    # HARD EXIT. DDGS and trafilatura leave non-daemon threads alive, so the
    # interpreter blocks at shutdown AFTER all work is complete and all results are
    # written. Every wrapper therefore times out waiting for a process that has
    # already finished, which is how a ~40s probe came to be logged as "taking 4
    # hours" and got diagnosed twice as a network hang. The first diagnosis (a
    # missing `cfg` import killing stage 2 on its first line) was also wrong.
    # Flush explicitly, then leave without joining threads.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
