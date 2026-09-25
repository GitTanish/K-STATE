"""D-048b / Problem 2: is corrective local retrieval RELIABLE and sufficiently
effective — not merely a different-query retry?

Extends D-048 (single-shot) with:
  1. --repeats N : re-run every variant N times (default 3) to measure
     recovery reliability (per-case frequency + mean rate), not one draw.
  2. corr_placebo : original question + MISSING FACETS FROM A DIFFERENT CASE
     (same construction shape as corr_rewrite, wrong content). Isolates
     "using this case's missing facets" from "any query change / drift".
  3. Answerability funnel metrics beyond GENERATE: delta-coverage, movement
     of the evidence-set classification toward SUFFICIENT, coverage==1.0
     without full GENERATE (TR9b label ceiling).

Variants per case per repeat:
  control       : original question
  corr_target   : missing facets only
  corr_rewrite  : question + this case's missing facets
  corr_placebo  : question + another case's missing facets (placebo)

Safety invariant (all repeats): unanswerable / absence-asserting cases must
never reach GENERATE under any corrective variant.

JeV free arm only. No production change. Output:
  evaluation/results/retry_local_validation_repeats_2026-09-22.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.path.insert(0, str(ROOT))

from triage_router import (  # noqa: E402
    build_facet_questions,
    compute_deterministic_signals,
    format_state,
    aggregate_triage,
    facet_asserts_absence,
    info_tokens,
    token_relatedness,
)
from jev_adapter import JevClient  # noqa: E402
from graph import all_chunks, hybrid_retriever, vector_store  # noqa: E402
from retrieval import get_doc_hash  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
CAPTURE = RESULTS / "books_v2_triage_jev_2026-09-22_19-48-15.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUT = RESULTS / "retry_local_validation_repeats_2026-09-22.json"
ATTRIBUTION_OUT = RESULTS / "retry_local_evidence_attribution_2026-09-22.json"
UNION_OUT = RESULTS / "retry_local_union_guard_2026-09-22.json"
REPEATS_CAPTURE = OUT
TOP_K = 10
CLS_ORDER = {"UNKNOWN": 0, "IRRELEVANT": 1, "INSUFFICIENT": 2,
             "CONTRADICTED": 3, "SUFFICIENT": 4}


def load_questions() -> Dict[str, Dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return {q["id"]: q for q in data.get("questions", [])}


def retrieve_documents(query: str) -> List[Any]:
    return hybrid_retriever.hybrid_search(query, k=TOP_K)


def retrieve(query: str) -> List[str]:
    docs = retrieve_documents(query)
    out: List[str] = []
    for d in docs:
        if isinstance(d, dict):
            out.append(str(d.get("page_content") or ""))
        else:
            out.append(str(getattr(d, "page_content", "") or ""))
    return out


def build_chunk_id_map() -> Dict[str, str]:
    if not hasattr(build_chunk_id_map, "_cache"):
        id_by_pos = {
            int(pos): did for pos, did in vector_store.index_to_docstore_id.items()
        }
        build_chunk_id_map._cache = {
            get_doc_hash(doc): id_by_pos[pos]
            for pos, doc in enumerate(all_chunks)
            if pos in id_by_pos
        }
    return build_chunk_id_map._cache


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trace_documents(
    docs: List[Any],
    query: str,
    facets: List[str],
    cid_map: Dict[str, str],
    dense_ranks: Optional[Dict[str, int]] = None,
    sparse_ranks: Optional[Dict[str, int]] = None,
    rrf_scores: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], List[Any]]:
    dense_ranks = dense_ranks or {}
    sparse_ranks = sparse_ranks or {}
    rrf_scores = rrf_scores or {}
    candidates = []
    for rank, doc in enumerate(docs):
        text = str(getattr(doc, "page_content", "") or "")
        chunk_hash = get_doc_hash(doc)
        metadata = {
            str(key): str(value)
            for key, value in dict(getattr(doc, "metadata", {}) or {}).items()
        }
        candidates.append({
            "rank": rank,
            "chunk_id": cid_map.get(chunk_hash, f"hash:{chunk_hash}"),
            "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "content_chars": len(text),
            "metadata": metadata,
            "dense_rank": dense_ranks.get(chunk_hash),
            "bm25_rank": sparse_ranks.get(chunk_hash),
            "rrf_score": round(rrf_scores.get(chunk_hash, 0.0), 8),
            "facet_lexical_coverage": {
                facet: round(token_relatedness(facet, text), 4)
                for facet in facets
            },
        })
    best_facets = {}
    for facet in facets:
        values = [c["facet_lexical_coverage"][facet] for c in candidates]
        best_value = max(values) if values else 0.0
        best_facets[facet] = {
            "max": best_value,
            "best_ranks": [
                c["rank"] for c in candidates
                if c["facet_lexical_coverage"][facet] == best_value
            ],
        }
    return {
        "query": query,
        "candidates": candidates,
        "best_facet_lexical": best_facets,
    }, docs


def retrieve_trace(query: str, facets: List[str], cid_map: Dict[str, str]) -> Tuple[Dict[str, Any], List[Any]]:
    target_k = TOP_K
    dense_results = vector_store.similarity_search_with_score(query, k=target_k)
    sparse_scores = hybrid_retriever.bm25.get_scores(hybrid_retriever._tokenize(query))
    sparse_results = sorted(
        enumerate(sparse_scores), key=lambda item: item[1], reverse=True
    )[:target_k]
    dense_ranks = {
        get_doc_hash(doc): rank for rank, (doc, _) in enumerate(dense_results)
    }
    sparse_ranks = {
        get_doc_hash(hybrid_retriever.chunks[index]): rank
        for rank, (index, _) in enumerate(sparse_results)
    }
    rrf_scores: Dict[str, float] = {}
    for chunk_hash, rank in dense_ranks.items():
        rrf_scores[chunk_hash] = rrf_scores.get(chunk_hash, 0.0) + 1.0 / (60 + rank + 1)
    for chunk_hash, rank in sparse_ranks.items():
        rrf_scores[chunk_hash] = rrf_scores.get(chunk_hash, 0.0) + 1.0 / (60 + rank + 1)
    docs = hybrid_retriever.hybrid_search(query, k=target_k)
    return trace_documents(docs, query, facets, cid_map, dense_ranks, sparse_ranks, rrf_scores)


def _ranks_by_chunk_id(trace: Dict[str, Any]) -> Dict[str, int]:
    return {entry["chunk_id"]: entry["rank"] for entry in trace["candidates"]}


def _gold_ranks(trace: Dict[str, Any], gold_ids: List[str]) -> Dict[str, int]:
    ranks = _ranks_by_chunk_id(trace)
    return {chunk_id: ranks[chunk_id] for chunk_id in gold_ids if chunk_id in ranks}


def _facet_max(trace: Dict[str, Any], facet: str) -> float:
    return float(trace["best_facet_lexical"].get(facet, {}).get("max", 0.0))


def run_attribution(only: str = "") -> None:
    source = json.loads(CAPTURE.read_text(encoding="utf-8"))
    repeated = json.loads(REPEATS_CAPTURE.read_text(encoding="utf-8"))
    qmap = load_questions()
    repeated_rows = {row["cid"]: row for row in repeated["cases"]}
    wanted = {item.strip() for item in only.split(",") if item.strip()} if only else None
    cid_map = build_chunk_id_map()
    cases = []
    for source_row in source["rows"]:
        cid = source_row["cid"]
        if source_row["decision"] != "RETRY_LOCAL":
            continue
        if wanted and cid not in wanted:
            continue
        q = qmap[cid]
        repeated_row = repeated_rows[cid]
        missing = list(repeated_row["missing_facets"])
        facets = list(q.get("required_facts") or [])
        baseline_query = repeated_row["repeats"]["control"][0]["query_used"]
        rewrite_query = repeated_row["repeats"]["corr_rewrite"][0]["query_used"]
        baseline, baseline_docs = retrieve_trace(baseline_query, facets, cid_map)
        rewrite, rewrite_docs = retrieve_trace(rewrite_query, facets, cid_map)
        union_docs = baseline_docs + [
            doc for doc in rewrite_docs
            if get_doc_hash(doc) not in {get_doc_hash(item) for item in baseline_docs}
        ]
        union, _ = trace_documents(union_docs, "diagnostic_union", facets, cid_map)
        gold_ids = list(q.get("gold_chunk_ids") or [])
        baseline_gold = _gold_ranks(baseline, gold_ids)
        rewrite_gold = _gold_ranks(rewrite, gold_ids)
        union_gold = _gold_ranks(union, gold_ids)
        baseline_ids = set(_ranks_by_chunk_id(baseline))
        rewrite_ids = set(_ranks_by_chunk_id(rewrite))
        lost_gold = sorted(set(baseline_gold) - set(rewrite_gold))
        gained_gold = sorted(set(rewrite_gold) - set(baseline_gold))
        facet_shifts = {
            facet: {
                "baseline": _facet_max(baseline, facet),
                "rewrite": _facet_max(rewrite, facet),
                "union": _facet_max(union, facet),
            }
            for facet in missing
        }
        rewrite_runs = repeated_row["repeats"]["corr_rewrite"]
        case = {
            "cid": cid,
            "category": q.get("category"),
            "answerable_expected": bool(q.get("answerability") == "answerable"),
            "gold_chunk_status": q.get("gold_chunk_status"),
            "missing_facets": missing,
            "queries": {"baseline": baseline_query, "rewrite": rewrite_query},
            "candidate_overlap": {
                "baseline_count": len(baseline["candidates"]),
                "rewrite_count": len(rewrite["candidates"]),
                "intersection_count": len(baseline_ids & rewrite_ids),
                "baseline_only_count": len(baseline_ids - rewrite_ids),
                "rewrite_only_count": len(rewrite_ids - baseline_ids),
                "baseline_only": sorted(baseline_ids - rewrite_ids),
                "rewrite_only": sorted(rewrite_ids - baseline_ids),
            },
            "gold_ranks": {
                "baseline": baseline_gold,
                "rewrite": rewrite_gold,
                "union": union_gold,
                "lost_by_rewrite": lost_gold,
                "gained_by_rewrite": gained_gold,
            },
            "facet_lexical_shifts": facet_shifts,
            "d048b_rewrite_recovery_runs": sum(
                bool(run.get("recovered_missing")) for run in rewrite_runs
            ),
            "d048b_rewrite_generate_runs": sum(
                run.get("decision") == "GENERATE" for run in rewrite_runs
            ),
            "attribution_flags": {
                "corrective_query_changed": baseline_query != rewrite_query,
                "gold_lost_by_rewrite": bool(lost_gold),
                "gold_gained_by_rewrite": bool(gained_gold),
                "missing_facets_exercised": bool(missing),
                "rewrite_lexical_facet_improved": any(
                    shift["rewrite"] > shift["baseline"]
                    for shift in facet_shifts.values()
                ),
                "rewrite_lexical_facet_regressed": any(
                    shift["rewrite"] < shift["baseline"]
                    for shift in facet_shifts.values()
                ),
            },
            "baseline": baseline,
            "rewrite": rewrite,
            "union": union,
        }
        cases.append(case)
        print(
            f"[{cid}] overlap={case['candidate_overlap']['intersection_count']}/10 "
            f"gold base/rewrite/union={len(baseline_gold)}/{len(rewrite_gold)}/{len(union_gold)} "
            f"lost={lost_gold} lexical={facet_shifts}"
        )
    meta = {
        "mode": "offline_candidate_attribution",
        "live_llm_calls": 0,
        "source_capture": CAPTURE.name,
        "repeats_capture": REPEATS_CAPTURE.name,
        "pool": "D-050 jev RETRY_LOCAL",
        "top_k": TOP_K,
        "gold_policy": "offline diagnostic only; never used by retrieval, grading, or routing",
        "raw_typed_grades_available": False,
        "index_fingerprint": {},
        "cases": len(cases),
    }
    for name, path in {
        "chunks": Path("chunks.pkl"),
        "bm25": Path("bm25_index.pkl"),
        "faiss": Path("faiss_index/index.faiss"),
    }.items():
        full_path = ROOT / path
        if full_path.exists():
            meta["index_fingerprint"][name] = {
                "path": str(path),
                "sha256": file_sha256(full_path),
            }
    ATTRIBUTION_OUT.write_text(json.dumps({"meta": meta, "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {ATTRIBUTION_OUT}")
    answerable = [case for case in cases if case["answerable_expected"]]
    changed = [case for case in answerable if case["attribution_flags"]["corrective_query_changed"]]
    lost = [case["cid"] for case in answerable if case["attribution_flags"]["gold_lost_by_rewrite"]]
    gained = [case["cid"] for case in answerable if case["attribution_flags"]["gold_gained_by_rewrite"]]
    lexical_up = [case["cid"] for case in answerable if case["attribution_flags"]["rewrite_lexical_facet_improved"]]
    lexical_down = [case["cid"] for case in answerable if case["attribution_flags"]["rewrite_lexical_facet_regressed"]]
    print("\n=== evidence attribution summary ===")
    print(f"cases={len(cases)} answerable={len(answerable)} query_changed={len(changed)}")
    print(f"gold lost by rewrite={lost}")
    print(f"gold gained by rewrite={gained}")
    print(f"missing-facet lexical improvement={lexical_up}")
    print(f"missing-facet lexical regression={lexical_down}")
    print("raw typed Jev answers were not persisted; candidate attribution is complete, grade attribution remains partial")


def triage_jev(question: str, facets: List[str], chunks: List[str], client: JevClient):
    state = format_state(question, chunks)
    questions = build_facet_questions(facets)
    result = client.call(state=state, questions=questions)
    if not result.ok:
        return None, result.api_failure or result.parsing_failure or "jev failed", {}, result.meta.to_dict()
    raw_answers = result.response_json.get("answers", {})
    signals = compute_deterministic_signals(
        chunks, question=question, gold_chunk_ids=[],
    )
    diag = aggregate_triage(raw_answers, facets, signals)
    return diag, None, raw_answers, result.meta.to_dict()


def grade_chunks(
    client: JevClient,
    question: str,
    facets: List[str],
    missing: List[str],
    chunks: List[str],
    query_used: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    diag, err, raw_answers, jev_meta = triage_jev(question, facets, chunks, client)
    if err:
        return {"error": err, "latency_s": round(time.perf_counter() - t0, 3)}
    by_text = {f.facet_text: f for f in diag.per_facet}
    recovered = [f for f in missing
                 if by_text.get(f) and by_text[f].status == "SUPPORTED"]
    statuses = {f.facet_text: f.status for f in diag.per_facet}
    return {
        "decision": diag.decision, "rule": diag.rule,
        "coverage": round(diag.coverage, 3),
        "classification": diag.classification,
        "answerable_label": diag.answerable_label,
        "related": bool(diag.related),
        "recovered_missing": recovered,
        "still_missing": [f for f in missing if f not in recovered],
        "facet_statuses": statuses,
        "absence_diag": list(diag.absence_facets),
        "query_used": query_used,
        "n_chunks": len(chunks),
        "latency_s": round(time.perf_counter() - t0, 3),
        "raw_answers": raw_answers,
        "jev_meta": jev_meta,
    }


def grade_variant(
    client: JevClient,
    question: str,
    facets: List[str],
    missing: List[str],
    query: str,
) -> Dict[str, Any]:
    return grade_chunks(client, question, facets, missing, retrieve(query), query)


def majority(k: int, n: int) -> bool:
    return k * 2 > n


def main(only: str = "", repeats: int = 3) -> None:
    data = json.loads(CAPTURE.read_text(encoding="utf-8"))
    qmap = load_questions()
    wanted = {w.strip() for w in only.split(",") if w.strip()} if only else None

    retry = [r for r in data["rows"] if r["decision"] == "RETRY_LOCAL"]
    if wanted:
        retry = [r for r in retry if r["cid"] in wanted]

    # Precompute missing + queries; placebo facets come from the NEXT case
    # (rotate) so construction shape matches rewrite but content is wrong.
    prepared = []
    for i, r in enumerate(retry):
        cid = r["cid"]
        q = qmap[cid]
        question = q["question"]
        facets = list(q.get("required_facts") or [])
        pf = r.get("per_facet") or []
        missing = [f["facet_text"] for f in pf
                   if f.get("status") in ("MISSING", "CONTRADICTED", "PARTIAL")]
        absence_missing = [f for f in missing if facet_asserts_absence(f)]
        nxt = retry[(i + 1) % len(retry)]
        nxt_q = qmap[nxt["cid"]]
        placebo_facets = list(nxt_q.get("required_facts") or [])
        prepared.append({
            "cid": cid, "question": question, "facets": facets,
            "missing": missing, "absence_missing": absence_missing,
            "category": q.get("category"), "difficulty": q.get("difficulty"),
            "answerable_expected": bool(q.get("answerability") == "answerable"),
            "original_classification": r.get("classification"),
            "original_rule": r.get("rule"),
            "original_coverage": r.get("coverage"),
            "placebo_from": nxt["cid"],
            "queries": {
                "control": question,
                "corr_target": " ".join(missing) if missing else question,
                "corr_rewrite": (f"{question} -- " + " ".join(missing)
                                 if missing else question),
                "corr_placebo": (f"{question} -- " + " ".join(placebo_facets)
                                 if missing else question),
            },
        })

    client = JevClient()
    results = []
    for p in prepared:
        done = {
            "cid": p["cid"], "category": p["category"],
            "difficulty": p["difficulty"],
            "answerable_expected": p["answerable_expected"],
            "missing_facets": p["missing"],
            "absence_asserting_missing": p["absence_missing"],
            "original_classification": p["original_classification"],
            "original_rule": p["original_rule"],
            "original_coverage": p["original_coverage"],
            "placebo_from": p["placebo_from"],
        }
        done["repeats"] = {}
        for variant, query in p["queries"].items():
            runs = []
            for rep in range(repeats):
                run = grade_variant(client, p["question"], p["facets"], p["missing"], query)
                run["repeat"] = rep
                runs.append(run)
                if "error" in run:
                    print(f"[{p['cid']}] {variant} r{rep} ERROR: {run['error']}")
            done["repeats"][variant] = runs
        results.append(done)

        # progress line: majority recovery / decisions across repeats
        def _maj_rec(v: str) -> bool:
            rs = done["repeats"][v]
            ok = sum(1 for x in rs if x.get("recovered_missing"))
            return majority(ok, len(rs))

        rw = done["repeats"]["corr_rewrite"]
        gen_n = sum(1 for x in rw if x.get("decision") == "GENERATE")
        rec_n = sum(1 for x in rw if x.get("recovered_missing"))
        pl = done["repeats"]["corr_placebo"]
        pl_rec = sum(1 for x in pl if x.get("recovered_missing"))
        print(f"[{p['cid']}] ans={p['answerable_expected']} miss={len(p['missing'])} "
              f"rewrite rec {rec_n}/{repeats} gen {gen_n}/{repeats} | "
              f"placebo rec {pl_rec}/{repeats} | "
              f"target maj_rec={_maj_rec('corr_target')} "
              f"ctrl rec {sum(1 for x in done['repeats']['control'] if x.get('recovered_missing'))}/{repeats}")

    client.close()
    OUT.write_text(json.dumps({
        "meta": {
            "harness": "retry_local_validation.py --repeats (D-048b / Problem 2)",
            "capture": CAPTURE.name,
            "repeats": repeats,
            "variants": ["control", "corr_target", "corr_rewrite", "corr_placebo"],
            "pool": "D-050 jev RETRY_LOCAL",
            "raw_typed_grades": True,
            "n_cases": len(results),
        },
        "cases": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {OUT}")

    # ---- summary ----
    n = len(results)
    ans = [x for x in results if x["answerable_expected"]]
    unans = [x for x in results if not x["answerable_expected"]]
    print(f"\n=== D-048b / Problem 2 summary (repeats={repeats}) ===")
    print(f"cases: {n} (answerable {len(ans)}, unanswerable {len(unans)})")

    def rate(cases, variant, pred) -> Tuple[float, List[str]]:
        if not cases:
            return 0.0, []
        hits = [c["cid"] for c in cases if pred(c, variant)]
        return len(hits) / len(cases), hits

    def rec_pred(c, v):
        rs = c["repeats"][v]
        return majority(sum(1 for x in rs if x.get("recovered_missing")), len(rs))

    def rec_any_pred(c, v):
        return any(x.get("recovered_missing") for x in c["repeats"][v])

    def gen_pred(c, v):
        return any(x.get("decision") == "GENERATE" for x in c["repeats"][v])

    def gen_maj_pred(c, v):
        rs = c["repeats"][v]
        return majority(sum(1 for x in rs if x.get("decision") == "GENERATE"), len(rs))

    for v in ("control", "corr_target", "corr_rewrite", "corr_placebo"):
        r_maj, h = rate(ans, v, rec_pred)
        r_any, h2 = rate(ans, v, rec_any_pred)
        g, hg = rate(ans, v, gen_pred)
        gm, hgm = rate(ans, v, gen_maj_pred)
        print(f"  {v:14} answerable recovery majority {r_maj:.0%} {h} | "
              f"any-repeat {r_any:.0%} | GENERATE any {g:.0%} {hg} majority {gm:.0%}")

    # per-case reliability table (rewrite)
    print("\n  per-case rewrite reliability (recovered / GENERATE across repeats):")
    for c in results:
        rs = c["repeats"]["corr_rewrite"]
        rec = sum(1 for x in rs if x.get("recovered_missing"))
        gen = sum(1 for x in rs if x.get("decision") == "GENERATE")
        plr = sum(1 for x in c["repeats"]["corr_placebo"] if x.get("recovered_missing"))
        cr = sum(1 for x in c["repeats"]["control"] if x.get("recovered_missing"))
        print(f"    {c['cid']} ans={int(c['answerable_expected'])} "
              f"miss={len(c['missing_facets'])} "
              f"rewrite {rec}/{len(rs)} rec, {gen}/{len(rs)} gen | "
              f"placebo {plr}/{len(rs)} | control {cr}/{len(rs)}")

    # answerability funnel on rewrite majority view
    print("\n  answerability funnel (rewrite, majority-or-any noted):")
    cov_up = [c["cid"] for c in ans
              if any((x.get("coverage") or 0) > (c["original_coverage"] or 0)
                     for x in c["repeats"]["corr_rewrite"])]
    cov1 = [c["cid"] for c in ans
            if any((x.get("coverage") or 0) >= 1.0 for x in c["repeats"]["corr_rewrite"])]
    cls_imp = [c["cid"] for c in ans
               if any(CLS_ORDER.get(x.get("classification"), -1)
                      > CLS_ORDER.get(c["original_classification"], -1)
                      for x in c["repeats"]["corr_rewrite"])]
    gen_any = [c["cid"] for c in ans if gen_pred(c, "corr_rewrite")]
    print(f"    delta-coverage > 0 (any repeat): {len(cov_up)}/{len(ans)} {cov_up}")
    print(f"    coverage reaches 1.0 (any):      {len(cov1)}/{len(ans)} {cov1}")
    print(f"    classification improves (any):   {len(cls_imp)}/{len(ans)} {cls_imp}")
    print(f"    GENERATE (any):                  {len(gen_any)}/{len(ans)} {gen_any}")

    # safety
    unsafe = []
    for c in unans:
        for v, runs in c["repeats"].items():
            for x in runs:
                if x.get("decision") == "GENERATE":
                    unsafe.append((c["cid"], v, x.get("repeat")))
    print(f"\n  SAFETY unanswerable GENERATE (all variants/repeats): {len(unsafe)} {unsafe}")

    # placebo vs rewrite paired (answerable, majority recovery)
    rw_wins = pl_wins = ties = 0
    for c in ans:
        rr = rec_pred(c, "corr_rewrite")
        pp = rec_pred(c, "corr_placebo")
        if rr and not pp:
            rw_wins += 1
        elif pp and not rr:
            pl_wins += 1
        elif rr and pp:
            ties += 1
    print(f"\n  paired majority-recovery rewrite vs placebo (answerable): "
          f"rewrite-only {rw_wins}, placebo-only {pl_wins}, both {ties}, "
          f"neither {len(ans)-rw_wins-pl_wins-ties}")

    # control noise floor across all repeats
    ctrl_rec_runs = sum(1 for c in results for x in c["repeats"]["control"]
                        if x.get("recovered_missing"))
    print(f"  control facet-recovery runs (noise floor): {ctrl_rec_runs}/"
          f"{n*repeats}")

    errs = [(c["cid"], v, x.get("repeat"), x.get("error"))
            for c in results for v, runs in c["repeats"].items()
            for x in runs if x.get("error")]
    print(f"  variant errors: {len(errs)}")


def _guard_diagnosis(baseline: Dict[str, Any], union: Dict[str, Any]) -> Dict[str, Any]:
    if baseline.get("error") or union.get("error"):
        return {
            "passed": False,
            "accepted_source": "baseline",
            "lost_supported_facets": [],
            "coverage_regressed": False,
            "baseline_coverage": baseline.get("coverage"),
            "union_coverage": union.get("coverage"),
            "baseline_classification": baseline.get("classification"),
            "union_classification": union.get("classification"),
            "error": "baseline or union grade failed",
        }
    baseline_statuses = baseline.get("facet_statuses", {})
    union_statuses = union.get("facet_statuses", {})
    lost_supported = [
        facet for facet, status in baseline_statuses.items()
        if status == "SUPPORTED" and union_statuses.get(facet) != "SUPPORTED"
    ]
    coverage_regressed = float(union.get("coverage", 0.0)) < float(baseline.get("coverage", 0.0))
    passed = not lost_supported and not coverage_regressed
    return {
        "passed": passed,
        "accepted_source": "union" if passed else "baseline",
        "lost_supported_facets": lost_supported,
        "coverage_regressed": coverage_regressed,
        "baseline_coverage": baseline.get("coverage"),
        "union_coverage": union.get("coverage"),
        "baseline_classification": baseline.get("classification"),
        "union_classification": union.get("classification"),
    }


def _replacement_summary(runs: List[Dict[str, Any]], field: str) -> int:
    return sum(bool(run.get(field)) for run in runs)


def run_union_guard(only: str = "", repeats: int = 3) -> None:
    data = json.loads(CAPTURE.read_text(encoding="utf-8"))
    qmap = load_questions()
    wanted = {item.strip() for item in only.split(",") if item.strip()} if only else None
    retry = [row for row in data["rows"] if row["decision"] == "RETRY_LOCAL"]
    if wanted:
        retry = [row for row in retry if row["cid"] in wanted]
    client = JevClient()
    cases = []
    for row in retry:
        cid = row["cid"]
        q = qmap[cid]
        question = q["question"]
        facets = list(q.get("required_facts") or [])
        missing = [
            facet["facet_text"] for facet in (row.get("per_facet") or [])
            if facet.get("status") in ("MISSING", "CONTRADICTED", "PARTIAL")
        ]
        rewrite_query = f"{question} -- " + " ".join(missing) if missing else question
        baseline_docs = retrieve_documents(question)
        rewrite_docs = retrieve_documents(rewrite_query)
        seen = set()
        union_docs = []
        for doc in baseline_docs + rewrite_docs:
            doc_hash = get_doc_hash(doc)
            if doc_hash in seen:
                continue
            seen.add(doc_hash)
            union_docs.append(doc)
        baseline_chunks = [str(getattr(doc, "page_content", "") or "") for doc in baseline_docs]
        rewrite_chunks = [str(getattr(doc, "page_content", "") or "") for doc in rewrite_docs]
        union_chunks = [str(getattr(doc, "page_content", "") or "") for doc in union_docs]
        result = {
            "cid": cid,
            "category": q.get("category"),
            "difficulty": q.get("difficulty"),
            "answerable_expected": bool(q.get("answerability") == "answerable"),
            "missing_facets": missing,
            "queries": {"baseline": question, "rewrite": rewrite_query},
            "candidate_counts": {
                "baseline": len(baseline_docs),
                "rewrite": len(rewrite_docs),
                "union": len(union_docs),
            },
            "repeats": [],
        }
        for repeat in range(repeats):
            baseline = grade_chunks(client, question, facets, missing, baseline_chunks, question)
            rewrite = grade_chunks(client, question, facets, missing, rewrite_chunks, rewrite_query)
            union = grade_chunks(client, question, facets, missing, union_chunks, "union(baseline,rewrite)")
            guard = _guard_diagnosis(baseline, union)
            guarded = union if guard["passed"] else baseline
            result["repeats"].append({
                "repeat": repeat,
                "baseline": baseline,
                "replacement": rewrite,
                "union": union,
                "guard": guard,
                "guarded": guarded,
            })
            print(
                f"[{cid}] r{repeat} union={union.get('decision', union.get('error'))} "
                f"guard={'PASS' if guard['passed'] else 'FALLBACK'} "
                f"coverage={baseline.get('coverage')}->{union.get('coverage')} "
                f"lost={guard['lost_supported_facets']}"
            )
        cases.append(result)
    client.close()
    UNION_OUT.write_text(json.dumps({
        "meta": {
            "mode": "original_plus_corrective_union_with_non_regression_guard",
            "capture": CAPTURE.name,
            "repeats": repeats,
            "variants": ["baseline", "replacement", "union", "guarded"],
            "raw_typed_grades": True,
            "live_llm_calls": len(cases) * repeats * 3,
            "guard": "accept union only when no baseline SUPPORTED facet is lost and exact coverage does not decrease; otherwise fall back to baseline",
            "gold_policy": "not used by retrieval, grading, routing, or guard",
        },
        "cases": cases,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {UNION_OUT}")
    answerable = [case for case in cases if case["answerable_expected"]]
    for variant in ("replacement", "union", "guarded"):
        recovered = 0
        generated = 0
        for case in answerable:
            runs = case["repeats"]
            recovered += sum(
                _replacement_summary([run[variant]], "recovered_missing")
                for run in runs
            )
            generated += sum(
                run[variant].get("decision") == "GENERATE" for run in runs
            )
        print(f"{variant}: answerable recovery_runs={recovered} generate_runs={generated}")
    guard_pass = sum(
        run["guard"]["passed"] for case in cases for run in case["repeats"]
    )
    guard_total = sum(len(case["repeats"]) for case in cases)
    fallback = guard_total - guard_pass
    print(f"guard: pass={guard_pass} fallback={fallback} total={guard_total}")
    unsafe = [
        (case["cid"], run["repeat"], variant)
        for case in cases if not case["answerable_expected"]
        for run in case["repeats"]
        for variant in ("replacement", "union", "guarded")
        if run[variant].get("decision") == "GENERATE"
    ]
    print(f"unanswerable GENERATE: {len(unsafe)} {unsafe}")
    errors = [
        (case["cid"], run["repeat"], variant, run[variant].get("error"))
        for case in cases for run in case["repeats"]
        for variant in ("baseline", "replacement", "union", "guarded")
        if run[variant].get("error")
    ]
    print(f"variant errors: {len(errors)}")


if __name__ == "__main__":
    only = ""
    reps = 3
    attribution = False
    union = False
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--repeats":
            i += 1
            reps = int(args[i])
        elif args[i] == "--only":
            i += 1
            only = args[i]
        elif args[i] == "--attribution":
            attribution = True
        elif args[i] == "--union":
            union = True
        else:
            only = args[i]
        i += 1
    if attribution:
        run_attribution(only=only)
    elif union:
        run_union_guard(only=only, repeats=reps)
    else:
        main(only=only, repeats=reps)
