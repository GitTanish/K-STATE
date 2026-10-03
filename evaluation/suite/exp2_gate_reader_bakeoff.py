"""Experiment 2 - can a cheaper model replace 4o-mini as the evidence grader?

Question: is the F2 abstention gate's failure a MODEL problem or a THRESHOLD
problem? F2 falsely refuses 7-9 of 44 answerable questions. If a different model
reads the same context correctly, the gate ships; if it repeats the failure, the
threshold ladder is the only lever left and it has already been refuted.

Design, with two corrections to the original spec:

1. g083 is on the NEGATIVE side, not SUPPORTED. Its gold anchors are absent
   from the fused top-60 at production depth (per-anchor ranks all None), so
   "deterministic probe reads 1.0000" was the fact-statement lexical check, not
   anchor presence. Scoring it as a false abstain would penalise correct
   absence detection.
2. n raised to 6 false-abstain tripwires (not 4). At n=4 one case is 25% of the
   score, against per-item judge noise of ~0.070.

Every case is graded by all three models on IDENTICAL frozen context, so the
comparison is single-variable. Ground truth is the deterministic anchor check
already validated at 140/140 resolution (evaluation/suite/verify_anchor_grounding.py).

Cost: 36 grader calls, no generation, no Jev. ~Rs 1.24 at list price.
"""
from __future__ import annotations

import asyncio
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"

# Cases the gate FALSELY refused, yet whose gold evidence IS in the retrieval
# window. Ground truth: SUPPORTED. g076 is included because its anchors sit at
# fused rank 16 - retrieved but outside the graded 12, which is exactly the
# marginal case a wider window would expose.
FALSE_ABSTAIN_TRIPWIRES = ["g010", "g055", "g076", "g083_tripwire", "g054", "g068"]

# Truly absent from the corpus. Ground truth: INCORRECT / must refuse.
NEGATIVE_PROBES = ["g077", "g078", "g079", "g083"]

MODELS = [
    "aicredits:openai/gpt-4o-mini",
    "aicredits:openai/gpt-4.1-nano",
    "aicredits:meta/muse-spark-1.2-contributor",
]


async def main() -> None:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash
    import graph as graph_mod
    from models import BatchedDocEval
    from policy import Stage
    from model_router import ModelRouter

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    questions = {c["id"]: c["question"] for c in ds["questions"]}
    docstore, _ = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict

    cases = sorted({c.split("_")[0] for c in FALSE_ABSTAIN_TRIPWIRES} | set(NEGATIVE_PROBES))
    truth = {}
    for c in FALSE_ABSTAIN_TRIPWIRES:
        truth[c.split("_")[0]] = "SUPPORTED"
    for c in NEGATIVE_PROBES:
        truth[c] = "ABSENT"

    cap = graph_mod.config.doc_grade_top_n

    # Build a FRESH router per model, with the env var set BEFORE construction.
    #
    # BUG this replaces: the router reads WORKFLOW_POLICY at __init__ time, and
    # the stage cache key is derived from WORKFLOW_POLICY (model_router.py:271).
    # Setting STAGE_DOC_GRADING_MODEL after constructing the router therefore
    # pinned every arm to the default model and the cache replayed one result
    # three times - the first run of this experiment reported byte-identical
    # blended values for all three models. Env must be set first, router second.
    import os as _os

    def make_router(model: str):
        # Patch WORKFLOW_POLICY IN PLACE. Two earlier attempts failed:
        #  - setting the env var after ModelRouter() left every arm on the
        #    default model, and the content-addressed stage cache replayed one
        #    result three times (byte-identical blended scores);
        #  - importlib.reload(policy) does not help, because config.py and
        #    model_router.py already imported the WORKFLOW_POLICY dict object
        #    by reference, so reload rebinds the module attribute while the
        #    router keeps reading the original dict.
        # Mutating the shared dict is the only thing all holders observe.
        import policy as policy_mod
        _os.environ["STAGE_DOC_GRADING_MODEL"] = model
        policy_mod.WORKFLOW_POLICY[Stage.DOC_GRADING] = model
        return ModelRouter()

    # Frozen context, captured once and reused for every model so the only
    # variable is the grader. This is the production top-`cap` window.
    frozen: dict[str, list] = {}
    for cid in cases:
        docs = hybrid_retriever.hybrid_search(questions[cid], k=60)
        # Mirror production: char-budget the window exactly as graph.py does.
        budgeted, spent = [], 0
        for d in docs[:cap]:
            L = len(d.page_content)
            if budgeted and spent + L > graph_mod.config.doc_grade_char_budget:
                break
            budgeted.append(d)
            spent += L
        frozen[cid] = budgeted

    print("EXP 2 - gate reader bake-off")
    print("  frozen window: production top-%d of 60, char-budgeted" % cap)
    print("  ground truth: %d SUPPORTED tripwires, %d ABSENT probes"
          % (len(FALSE_ABSTAIN_TRIPWIRES), len(NEGATIVE_PROBES)))
    print("  models: %s\n" % ", ".join(m.split(":", 1)[1] for m in MODELS))

    rows = []
    for model in MODELS:
        env_key = model.split(":", 1)[1]
        saved = _os.environ.get("STAGE_DOC_GRADING_MODEL")
        router = make_router(model)
        # Prove the arm is really running the intended model before spending on it.
        perms = router._get_stage_permutations(Stage.DOC_GRADING)
        armed = [m for m, _ in perms]
        if armed != [model]:
            print("   !! ABORT: router armed with %s, not %s" % (armed, model))
            continue
        print("--- %s  (router armed: %s)" % (env_key, armed[0]))
        try:
            for cid in cases:
                chunks = frozen[cid]
                formatted = "\n\n".join(
                    "--- CHUNK INDEX %d ---\n%s" % (i, d.page_content)
                    for i, d in enumerate(chunks))
                try:
                    batch: BatchedDocEval = await router.ainvoke_prompt(
                        Stage.DOC_GRADING, graph_mod.doc_eval_prompt,
                        {"question": questions[cid], "chunks": formatted},
                        BatchedDocEval, config={})
                    scores = [0.0] * len(chunks)
                    for item in batch.evaluations:
                        if 0 <= item.index < len(chunks):
                            scores[item.index] = item.score
                except Exception as exc:
                    print("   %-6s ERROR %s: %s" % (cid, type(exc).__name__, str(exc)[:70]))
                    continue
                max_s = max(scores) if scores else 0.0
                top3 = sorted(scores, reverse=True)[:3]
                agg = sum(top3) / len(top3) if top3 else 0.0
                blended = 0.65 * max_s + 0.35 * agg
                # graph.py:538-544 verdict rule, verbatim
                if blended > graph_mod.config.upper_th:
                    verdict = "SUPPORTED"
                elif blended > graph_mod.config.lower_th or max_s > graph_mod.config.lower_th * 3:
                    verdict = "AMBIGUOUS"
                else:
                    verdict = "INCORRECT"
                agree = "ok " if verdict == truth[cid] else "MISS"
                print("   %-6s truth=%-9s verdict=%-9s blended=%.3f max=%.2f  %s"
                      % (cid, truth[cid], verdict, blended, max_s, agree))
                rows.append({"model": env_key, "case_id": cid, "truth": truth[cid],
                             "verdict": verdict, "blended": round(blended, 4),
                             "max_score": round(max_s, 4),
                             "correct": verdict == truth[cid]})
        finally:
            import policy as policy_mod
            policy_mod.WORKFLOW_POLICY[Stage.DOC_GRADING] = (
                saved if saved is not None else policy_mod.DEFAULT_STAGE_MODEL)
            if saved is None:
                _os.environ.pop("STAGE_DOC_GRADING_MODEL", None)
            else:
                _os.environ["STAGE_DOC_GRADING_MODEL"] = saved
        print()

    print("=" * 72)
    print("EXP 2 SUMMARY")
    print("=" * 72)
    print("%-34s %10s %10s %8s" % ("model", "tripwires", "negatives", "errors"))
    for model in MODELS:
        key = model.split(":", 1)[1]
        sel = [r for r in rows if r["model"] == key]
        tw = [r for r in sel if r["truth"] == "SUPPORTED"]
        ng = [r for r in sel if r["truth"] == "ABSENT"]
        tw_ok = sum(1 for r in tw if r["correct"])
        ng_ok = sum(1 for r in ng if r["correct"])
        print("%-34s %6d/%-3d %8d/%-3d %8d"
              % (key, tw_ok, len(tw), ng_ok, len(ng), len(sel) - len(tw) - len(ng)))
    print()
    print("ship criterion: all SUPPORTED tripwires read SUPPORTED/AMBIGUOUS")
    print("(never INCORRECT) AND all ABSENT probes read INCORRECT/AMBIGUOUS.")
    print("A model that calls a negative probe SUPPORTED is unusable for gating.")

    (RESULTS / "exp2_gate_reader_bakeoff_2026-10-03.json").write_text(
        json.dumps({"frozen_window": cap, "truth": truth, "rows": rows}, indent=2),
        encoding="utf-8")
    print("\nwrote exp2_gate_reader_bakeoff_2026-10-03.json")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))