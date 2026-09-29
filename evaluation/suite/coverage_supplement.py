"""Small experiment: does a targeted coverage check recover omitted facts?

The measured failure mode in the best arm is omission, not error: 16 of 19
non-supported facts had their gold anchor present in the context and were simply
not stated. Answer length does not explain it - full-coverage answers average
1,126 chars and partial-coverage answers 1,092 - so neither max_tokens nor a
"be more complete" instruction can help. The model has no idea it is skipping
something.

So test the targeted version: derive what the question requires, identify what the
answer omits, then answer only those omissions and append. Three calls per case.

This is a MECHANISM probe, not an unbiased end-to-end evaluation: the cases are
selected using gold labels (cases known to be partial), so any gain is an upper
bound. An honest end-to-end number needs the check run on all 44.

Cost: 3 calls x N cases, prompt carries the full k=20 context (~4.5k tokens).
Judge scoring afterwards is free (Jev).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"
SOURCE = "gen_norefine_enumerate_k20_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"
# Cases with the most recoverable omissions, from the free diagnostic.
DEFAULT_CASES = ("g005", "g050", "g052", "g062")

DERIVE = """\
You are analysing a question that a student asked about a machine-learning textbook.

List the specific, concrete facts a complete answer must state. Each fact must be
one checkable assertion with its own technical content - a named technique, a
formula, a parameter value, a comparison, or a specific limitation. Do NOT write
vague items like "explains the method".

Rules:
- One assertion per line, numbered.
- Each line must be independently verifiable as present or absent in an answer.
- Prefer specific detail (equations, names, numbers) over general statements.
- 2 to 6 lines. No preamble.

Question: {question}

Context:
{context}

Required facts:"""

CHECK = """\
A student answered the question below. Some answers silently skip required
specific content.

Required facts:
{facts}

Student answer:
{answer}

For each required fact, decide whether the answer actually states it. Judge only
whether the fact is present - an equivalent wording still counts, but a general
statement on the same topic does not.

Return the facts that are MISSING, one per line, copied verbatim from the list.
Return nothing at all if none are missing. No preamble, no commentary.

Missing facts:"""

SUPPLEMENT = """\
You are extracting omitted technical facts from a context, NOT writing an answer.

For each point below:
1. Find the exact span in the CONTEXT that directly asserts it.
2. If such a span exists, output the point followed by that span copied EXACTLY,
   character for character, between <q> and </q> tags.
3. If no span in the context directly states it, output NOT_SUPPORTED instead.

CRITICAL RULES:
- The text between <q> and </q> must appear verbatim in the context. Do not
  paraphrase, reformat, reorder, correct notation, or tidy it.
- Never extrapolate, infer, complete, or supply a fact from general knowledge.
- Never add commentary, explanation, or anything not asked for.
- If you cannot find an exact span, NOT_SUPPORTED is the correct and expected
  answer. It is not a failure.

Format, one block per point, nothing else:
POINT: <the point>
STATUS: <q>exact span</q>   or   STATUS: NOT_SUPPORTED

Points to extract:
{facts}

Context:
{context}"""

import re as _re

_BLOCK = _re.compile(
    r"POINT:\s*(?P<point>.*?)\s*STATUS:\s*(?P<status>.*?)(?=\n\s*POINT:|\Z)",
    _re.S | _re.I,
)
_QUOTE = _re.compile(r"<q>(?P<quote>.*?)</q>", _re.S)


def _norm(text: str) -> str:
    return _re.sub(r"\s+", " ", text).strip()


def grounded_supplement(raw: str, context: str) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic containment guard.

    A supplemented point is kept only if the model returned a quote and that
    quote appears VERBATIM in the retrieved context. Everything else is dropped.
    This enforces the grounding requirement in code rather than trusting the
    model to obey a negative instruction, because the CRAG scale penalises an
    unsupported claim at -1.0 against +0.5 for a merely incomplete answer: one
    hallucination costs 1.5 points, so five hallucinations erase fifteen
    improvements.
    """
    haystack = _norm(context)
    kept: list[str] = []
    audit: list[dict[str, Any]] = []
    for m in _BLOCK.finditer(raw or ""):
        point = _norm(m.group("point"))
        status = m.group("status")
        q = _QUOTE.search(status)
        if not q:
            audit.append({"point": point[:80], "kept": False, "reason": "no quote returned"})
            continue
        quote = _norm(q.group("quote"))
        if len(quote) < 25:
            audit.append({"point": point[:80], "kept": False, "reason": "quote too short to be evidence"})
            continue
        if quote not in haystack:
            audit.append({"point": point[:80], "kept": False, "reason": "quote not verbatim in context"})
            continue
        kept.append(f"{point}: {quote}")
        audit.append({"point": point[:80], "kept": True, "quote_chars": len(quote)})
    return ("\n".join(kept) if kept else ""), audit


def chunk_texts() -> dict[str, str]:
    from graph import all_chunks, vector_store

    out: dict[str, str] = {}
    for i, doc in enumerate(all_chunks):
        did = vector_store.index_to_docstore_id.get(i)
        if did:
            out[str(did)] = str(doc.page_content)
    return out


async def ask(router, stage, template: str, payload: dict[str, str]) -> str:
    from langchain_core.prompts import ChatPromptTemplate
    from policy import Stage

    prompt = ChatPromptTemplate.from_messages([("human", template)])
    pieces = []
    async for piece in router.astream_text(
        getattr(Stage, stage), prompt, payload, config={}
    ):
        pieces.append(piece)
    return "".join(pieces).strip()


def parse_numbered(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        stripped = line.lstrip("0123456789.)\t ").strip()
        if len(stripped) > 3:
            out.append(stripped)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--output", default=str(RESULTS / "coverage_supplement_probe_2026-09-26.json"))
    args = ap.parse_args()

    os.environ["KSTATE_STAGE_CACHE"] = "0"
    os.environ["STAGE_FINAL_MODEL"] = "aicredits:openai/gpt-4o-mini"
    os.environ["STAGE_REFINEMENT_MODEL"] = "aicredits:openai/gpt-4o-mini"

    import graph as graph_module

    router = graph_module.router
    texts = chunk_texts()
    bench = json.loads((RESULTS / SOURCE).read_text(encoding="utf-8"))
    wanted = {c.strip() for c in args.cases.split(",") if c.strip()}

    out_cases = []
    print("COVERAGE-SUPPLEMENT PROBE (mechanism probe, gold-selected cases)\n")
    for case in bench["cases"]:
        cid = case["case_id"]
        if cid not in wanted:
            continue
        entry = case["answers"][ARM]
        answer = entry["answer"]
        ctx = "\n\n".join(
            t for t in (texts.get(str(i)) for i in entry.get("candidate_ids") or []) if t
        )
        if not ctx:
            print(f"  {cid}: no context re-derived, skipping")
            continue

        derived = parse_numbered(await ask(router, "FINAL", DERIVE, {"question": entry["question"], "context": ctx}))
        print(f"  {cid}: derived {len(derived)} required facts")
        if not derived:
            continue

        missing_raw = await ask(router, "FINAL", CHECK, {
            "facts": "\n".join(f"{i+1}. {f}" for i, f in enumerate(derived)),
            "answer": answer,
        })
        missing = [f for f in derived if any(f[:45].lower() in m.lower() for m in parse_numbered(missing_raw))]
        print(f"  {cid}: model reports {len(missing)} missing -> {[m[:60] for m in missing]}")

        supplement = ""
        audit: list[dict[str, Any]] = []
        if missing:
            raw = await ask(router, "FINAL", SUPPLEMENT, {
                "facts": "\n".join(f"- {m}" for m in missing),
                "context": ctx,
            })
            supplement, audit = grounded_supplement(raw, ctx)
            dropped = sum(1 for a in audit if not a["kept"])
            print(f"  {cid}: quote guard kept {len(audit) - dropped}/{len(audit)} points "
                  f"(dropped: {[a['reason'] for a in audit if not a['kept']]})")
            if not supplement:
                print(f"  {cid}: supplement fully suppressed by the guard; answer unchanged")

        merged = answer + ("\n\n" + supplement if supplement else "")
        out_cases.append({
            "case_id": cid,
            "category": case.get("category"),
            "question": entry["question"],
            "required_facts": case.get("required_facts", []),
            "reference_answer": case.get("reference_answer", ""),
            "answers": {ARM: {
                **entry,
                "answer": merged,
                "base_answer": answer,
                "derived_facts": derived,
                "reported_missing": missing,
                "supplement": supplement,
                "supplement_audit": audit,
                "n_chunks": entry.get("n_chunks"),
                "candidate_ids": entry.get("candidate_ids"),
                "usage": {"prompt": 0, "completion": 0, "total": 0},
            }},
        })
        print(f"  {cid}: answer {len(answer)} -> {len(merged)} chars")

    report = {
        "probe": "coverage_supplement",
        "source_artifact": SOURCE,
        "arm": ARM,
        "cases": [c["case_id"] for c in out_cases],
        "caveat": "gold-selected cases: an upper bound on the mechanism, NOT an "
                  "unbiased end-to-end measurement",
        "n_cases": len(out_cases),
    }
    # Benchmark-shaped so the atomic judge can score the augmented answers.
    bench_out = {**bench, "meta": {**bench["meta"], "probe": "coverage_supplement"}, "cases": out_cases}
    (RESULTS / "coverage_supplement_bench_2026-09-26.json").write_text(
        json.dumps(bench_out, indent=2), encoding="utf-8"
    )
    (RESULTS / "coverage_supplement_probe_2026-09-26.json").write_text(
        json.dumps({**report, "detail": out_cases}, indent=2), encoding="utf-8"
    )
    print(f"\nwrote {len(out_cases)} augmented cases; next: atomic judge over "
          "coverage_supplement_bench_2026-09-26.json")


if __name__ == "__main__":
    asyncio.run(main())
