"""Arm 1 - strict context-centric prompt on the TRUE single-fact failures.

Brief correction: the experiment brief listed g010, g050, g052, g054, g068, g071
as "6 single-fact generator dropouts". Measured, g050, g052 and g071 each miss
TWO facts, so a case-level pass criterion (partial -> 1.0) is unreachable for
them regardless of prompt quality. The true single-fact set is g010, g049, g054,
g068, g069, with g072 as control.

Step 0 established max context actually sent is 14,983 of the 16,000
max_refined_chars cap, so the cap never bound and is not a variable here.

Design notes:
- Context is FROZEN from the cached production run. No retrieval happens in this
  arm, so the only variable is the prompt.
- Judge is the same atomic fact judge used everywhere else (Jev, k=3, mode
  vote), blind to which prompt produced the answer.
- The baseline column is re-scored from the SAME artifact with the SAME judge, so
  the comparison is like-for-like rather than against a stored number.
- Control g072 must not regress. It is included precisely because it already
  retrieves its evidence and still fails on synthesis, which makes it the purest
  read on whether the strict prompt helps synthesis rather than retrieval.

Cost: 6 generations on 4o-mini + judge-only rescoring (INR 0).
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"

SINGLE_FACT = ["g010", "g049", "g054", "g068", "g069"]
CONTROL = ["g072"]
TARGETS = SINGLE_FACT + CONTROL

STRICT_PROMPT = (
    "You are an expert technical textbook synthesizer answering strictly from the "
    "supplied context.\n"
    "Provide an exhaustive, technically rigorous answer containing EVERY relevant "
    "formula, definition, theorem condition, and mathematical step present in the "
    "context.\n\n"
    "Execution Rules:\n"
    "1. Deconstruct: extract all specific mathematical conditions, bounds, "
    "definitions, and equations from the context that relate to the question.\n"
    "2. Enumerate: present each technical fact as an independent bullet point.\n"
    "3. Verbatim fidelity: preserve the context's exact notation, variable names, "
    "and equation numbers.\n"
    "4. No summarization: do not omit intermediate derivation steps or algebraic "
    "constraints as 'incidental'.\n"
    "5. Evidence-bound: state only what is explicitly supported. Never extrapolate "
    "beyond the context."
)


async def main() -> int:
    from langchain_core.prompts import ChatPromptTemplate
    from model_router import ModelRouter
    from policy import Stage
    import graph as graph_mod
    from atomic_fact_judge import judge_case_arm

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    prod = json.loads((RESULTS / "production_graph_4omini_2026-09-27.json").read_text(encoding="utf-8"))
    judged = json.loads((RESULTS / "_ctx_prod" / "atomic_production_graph_4omini_2026-09-27.json").read_text(encoding="utf-8"))

    arm = list(prod["cases"][0]["answers"])[0]
    frozen = {c["case_id"]: c["answers"][arm] for c in prod["cases"]}

    facts_by_case = {}
    anchor_ids: dict[str, list[str]] = {}
    for c in ds["questions"]:
        facts_by_case[c["id"]] = c.get("required_facts") or []
        for g in c.get("fact_anchors") or []:
            anchor_ids[g["fact_id"]] = [a["chunk_id"] for a in (g.get("anchors") or [])]

    base_by_case = {}
    for r in judged["rows"]:
        if r["arm"] != arm:
            continue
        miss = [f for f in r["per_fact"] if f["state"] == "missing"]
        base_by_case[r["case_id"]] = {
            "facts": len(r["per_fact"]), "missing": len(miss),
            "coverage": round(1 - len(miss) / len(r["per_fact"]), 4) if r["per_fact"] else 0.0,
            "contradicted": sum(1 for f in r["per_fact"] if f["state"] == "contradicted"),
        }

    prompt = ChatPromptTemplate.from_messages([
        ("system", STRICT_PROMPT),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ])

    router = ModelRouter()
    print("generating with the strict context-centric prompt on %d cases ..." % len(TARGETS), flush=True)
    generated = {}
    for cid in TARGETS:
        entry = frozen.get(cid)
        if not entry:
            print("  %s MISSING from frozen artifact" % cid)
            continue
        # ainvoke_text(stage, prompt, payload, config) -> str. There is no plain
        # `ainvoke`; the router exposes ainvoke_prompt (structured) and
        # ainvoke_text (raw completion).
        try:
            text = await router.ainvoke_text(
                Stage.FINAL, prompt,
                {"question": next(c["question"] for c in ds["questions"] if c["id"] == cid),
                 "context": entry.get("context", "")},
                # config={} not graph_mod.config: the router forwards this to
                # langchain's ensure_config, which calls .items() on it. The
                # pydantic Config has no .items() - same trap as Exp 2.
                config={})
            generated[cid] = str(text)
        except Exception as exc:
            print("  %s generation FAILED: %s: %s" % (cid, type(exc).__name__, str(exc)[:60]))
    print("  generated %d/%d\n" % (len(generated), len(TARGETS)))

    print("judging with the atomic fact judge (Jev, k=3, mode vote) ...", flush=True)
    out_rows = []
    for cid in TARGETS:
        if cid not in generated:
            continue
        facts = facts_by_case.get(cid, [])
        # judge_case_arm reads fact["gold_chunk_ids"] for anchor_in_context.
        fact_dicts = [{"fact_id": "%s-f%02d" % (cid, i), "statement": s,
                       "gold_chunk_ids": anchor_ids.get("%s-f%02d" % (cid, i), [])}
                      for i, s in enumerate(facts, start=1)]
        # signature: judge_case_arm(case_id, arm, answer, candidate_ids, question,
        # facts, k, context=""). Passing the frozen context matters: without it
        # the judge runs context-free, which is the invalid configuration that
        # produced unsupported_rate 0.727-0.796 in EVALUATION.md 8.7.
        res = judge_case_arm(
            cid, "arm1_strict", generated[cid], [],
            next(c["question"] for c in ds["questions"] if c["id"] == cid),
            fact_dicts, 3,
            context=frozen[cid].get("context", ""))
        pf = res.get("per_fact", [])
        miss = [f for f in pf if f["state"] == "missing"]
        cov = round(1 - len(miss) / len(pf), 4) if pf else 0.0
        contra = sum(1 for f in pf if f["state"] == "contradicted")
        base = base_by_case.get(cid, {})
        out_rows.append({
            "case_id": cid, "role": "single_fact" if cid in SINGLE_FACT else "control",
            "baseline_coverage": base.get("coverage"), "strict_coverage": cov,
            "baseline_missing": base.get("missing"), "strict_missing": len(miss),
            "baseline_contradicted": base.get("contradicted"), "strict_contradicted": contra,
            "flipped_to_full": base.get("coverage", 0) < 1.0 and cov == 1.0,
            "regressed": cov < base.get("coverage", 0),
        })
        print("  %-5s %-11s baseline cov %.3f (miss %s, contra %s) -> strict cov %.3f (miss %d, contra %d)"
              % (cid, out_rows[-1]["role"], base.get("coverage", 0), base.get("missing"),
                 base.get("contradicted"), cov, len(miss), contra))

    singles = [r for r in out_rows if r["role"] == "single_fact"]
    ctrl = [r for r in out_rows if r["role"] == "control"]
    flipped = [r for r in singles if r["flipped_to_full"]]
    reg = [r for r in out_rows if r["regressed"]]
    ctrl_hallucinated = [r for r in ctrl if r["strict_contradicted"] > r["baseline_contradicted"]]

    print("\n" + "=" * 74)
    print("ARM 1 - strict context-centric prompt (frozen context, %d cases)" % len(out_rows))
    print("=" * 74)
    print("  single-fact cases                 : %d" % len(singles))
    print("  flipped partial -> full           : %d  %s  (threshold >=4/6)"
          % (len(flipped), [r["case_id"] for r in flipped]))
    print("  regressed                        : %d  %s"
          % (len(reg), [r["case_id"] for r in reg]))
    print("  control hallucinations introduced: %d  %s"
          % (len(ctrl_hallucinated), [r["case_id"] for r in ctrl_hallucinated]))
    if ctrl:
        c = ctrl[0]
        print("  control %s coverage %.3f -> %.3f, contradictions %s -> %s"
              % (c["case_id"], c["baseline_coverage"], c["strict_coverage"],
                 c["baseline_contradicted"], c["strict_contradicted"]))

    (RESULTS / "arm1_strict_prompt_2026-10-03.json").write_text(
        json.dumps({"rows": out_rows, "targets": TARGETS,
                    "note": "brief listed g050/g052/g071 as single-fact; they miss 2 facts each"},
                   indent=2), encoding="utf-8")
    print("\nwrote arm1_strict_prompt_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))