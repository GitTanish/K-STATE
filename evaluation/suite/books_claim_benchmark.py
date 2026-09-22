"""D-044: 43 answerable books_v2 cases on production retrieval evidence.

Real inputs straight from evaluation/datasets/books_v2.json (utf-8-sig):
    question, required_facts (claims), gold_chunk_ids, gold_chunk_status,
    expected_verdict / accept_verdicts.
Evidence = LIVE top-10 hybrid retrieval (graph.hybrid_retriever) with the
docstore UUID of every retrieved chunk attached (get_doc_hash ->
index_to_docstore_id), so the quote-containment guard and the
gold-chunk-present / rank deterministic signals operate on REAL noisy
retrieval — not the synthetic 26 cases.

Two graders on identical evidence:
  A) GPT-OSS-120b claim pipeline  (claim_evaluator.evaluate_claims,
     quote-containment guard, fail-closed)
  B) Jev 1.13 (System One)        (claim-level noul/choice probe -> per-claim
     status; plus the holistic verdict as the independent tripwire)

Purpose: reveal whether Jev's conservative UNSUPPORTED lean stays useful on
realistic retrieval rather than the synthetic 26-case set, and whether the
GPT-OSS quote-verified SUPPORTED rate holds >=40/43 with <=1 FALSE-CORRECT
on noisy retrieval (D-042 success criteria).

Run (Groq key via env; cache off; frozen constraints):
    $env:GROQ_API_KEYS=... ; $env:KSTATE_STAGE_CACHE="0"
    python -B -X utf8 evaluation/suite/books_claim_benchmark.py

Output:
    evaluation/results/books_claim_benchmark_gptoss_jev_2026-09-18.json
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
TOP_K = 10

if not any(k in os.environ for k in ("GROQ_API_KEY",)):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

# Pick the stage model from --model BEFORE importing graph (model_router binds
# WORKFLOW_POLICY at import time; policy.reload() does not rebind it).
_argv_model = None
if "--model" in sys.argv:
    _argv_model = sys.argv[sys.argv.index("--model") + 1]
_default_grade = "groq:openai/gpt-oss-120b"
_model_override = _argv_model or os.getenv("STAGE_DOC_GRADING_MODEL")
os.environ["STAGE_DOC_GRADING_MODEL"] = _model_override or _default_grade

from graph import all_chunks, hybrid_retriever, vector_store  # noqa: E402
from retrieval import get_doc_hash  # noqa: E402


def build_chunk_id_map() -> Dict[str, str]:
    """Map content-hash -> docstore UUID (v2 pipeline). FAISS index position
    == all_chunks index order, so index_to_docstore_id[pos] is the UUID."""
    id_by_pos = {
        int(pos): did for pos, did in vector_store.index_to_docstore_id.items()
    }
    return {
        get_doc_hash(d): id_by_pos[i]
        for i, d in enumerate(all_chunks)
        if i in id_by_pos
    }


def load_answerable() -> List[Dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return [
        q for q in data["questions"]
        if (q.get("category") or "") != "unanswerable"
    ]


async def run_case(
    router: Any,
    client: Any,
    q: Dict[str, Any],
    cid_map: Dict[str, str],
    model_name: str,
) -> Dict[str, Any]:
    from claim_evaluator import evaluate_claims
    from jev_adapter import (
        JevResult,
        build_claim_questions,
        derive_claim_status,
        extract_holistic_verdict,
        format_state,
        format_state_holistic,
    )

    qid = q["id"]
    question = q["question"]
    claims: List[str] = list(q.get("required_facts") or [])
    gold_ids: List[str] = list(q.get("gold_chunk_ids") or [])
    gold_status = q.get("gold_chunk_status", "unknown")
    expected = q.get("expected_verdict", "CORRECT")

    docs = hybrid_retriever.hybrid_search(question, k=TOP_K)
    chunks = [d.page_content for d in docs]
    chunk_ids = []
    for d in docs:
        h = get_doc_hash(d)
        chunk_ids.append(cid_map.get(h, f"?{len(chunk_ids)}"))

    gold_present = bool(set(gold_ids) & set(chunk_ids))
    gold_rank = None
    if gold_present:
        gold_rank = min(
            (i for i, cid in enumerate(chunk_ids) if cid in set(gold_ids))
        )

    row: Dict[str, Any] = {
        "cid": qid,
        "question": question,
        "category": q.get("category"),
        "difficulty": q.get("difficulty"),
        "expected": expected,
        "n_chunks": len(chunks),
        "chunk_ids": chunk_ids,
        "gold_chunk_status": gold_status,
        "gold_chunk_ids": gold_ids,
        "gold_present": gold_present,
        "gold_rank": gold_rank,
        "model": model_name,
    }

    # ---- Arm A: GPT-OSS claim pipeline -----------------------------------
    t0 = time.perf_counter()
    try:
        ev = await evaluate_claims(
            router, question, chunks, claims,
            answerable=True, gold_chunk_ids=gold_ids, chunk_ids=chunk_ids,
        )
        row["gptoss"] = {
            "verdict": ev.verdict,
            "rule": ev.rule,
            "support": ev.support,
            "related": bool(ev.related),
            "signals": ev.signals.to_dict(),
            "claims": [
                {
                    "index": c.claim_index,
                    "claim_text": c.claim_text,
                    "status": c.status,
                    "evidence_chunk_ids": c.evidence_chunk_ids,
                    "evidence_quote": c.evidence_quote,
                    "quote_verified": c.quote_verified,
                    "confidence": c.confidence,
                    "reason": c.reason,
                }
                for c in ev.claim_results
            ],
            "explain": list(ev.explain),
        }
    except Exception as exc:
        row["gptoss"] = {
            "verdict": "ERROR",
            "rule": None, "support": 0.0, "related": False,
            "signals": {}, "claims": [],
            "explain": [f"evaluate_claims raised: {exc!r}"],
        }
    row["gptoss"]["latency_s"] = time.perf_counter() - t0

    # ---- Arm B: Jev claim-level (single System One call) -----------------
    t0 = time.perf_counter()
    st = format_state(question, claims, chunks)
    questions = build_claim_questions(claims, chunks)
    jr: JevResult = client.call(state=st, questions=questions)
    row["jev_claim"] = {
        "ok": jr.ok,
        "latency_s": time.perf_counter() - t0,
        "meta": jr.meta.to_dict(),
        "api_failure": jr.api_failure,
        "parsing_failure": jr.parsing_failure,
        "claims": [],
    }
    if jr.ok and jr.response_json is not None:
        answers = jr.response_json.get("answers", {})
        for ci in range(len(claims)):
            row["jev_claim"]["claims"].append(
                derive_claim_status(answers, f"c{ci}")
            )

    # ---- Arm B2: Jev holistic (independent tripwire verdict) -------------
    t0 = time.perf_counter()
    from jev_adapter import build_holistic_question
    hst = format_state_holistic(question, claims, chunks)
    hjr: JevResult = client.call(state=hst, questions=build_holistic_question())
    row["jev_holistic"] = {
        "ok": hjr.ok,
        "latency_s": time.perf_counter() - t0,
        "meta": hjr.meta.to_dict(),
        "api_failure": hjr.api_failure,
        "parsing_failure": hjr.parsing_failure,
        "verdict": extract_holistic_verdict(hjr),
    }
    if row["jev_holistic"]["verdict"] is None:
        row["jev_holistic"]["reason"] = "no/parses-as-invalid verdict"

    return row


def derive_policy_verdict(jev_claim: Dict[str, Any]) -> str:
    """P1 unanimity: CORRECT only if every claim is SUPPORTED."""
    if not jev_claim.get("ok"):
        return "ERROR"
    statuses = [c["status"] for c in jev_claim["claims"]]
    if not statuses:
        return "ERROR"
    if all(s == "SUPPORTED" for s in statuses):
        return "CORRECT"
    if any(s == "CONTRADICTED" for s in statuses):
        return "INCORRECT"
    supported = sum(1 for s in statuses if s in ("SUPPORTED", "PARTIAL"))
    if supported / len(statuses) >= 0.66:
        return "AMBIGUOUS"
    return "UNSUPPORTED"


def format_report(rows: List[Dict[str, Any]], detail: bool = False) -> str:
    n = len(rows)
    lines: List[str] = [f"books_v2 claim benchmark — {n} answerable cases", "=" * 78]

    gv: List[str] = []
    jv: List[str] = []
    hv: List[str] = []
    qv_all = 0          # quote-verified SUPPORTED on every claim
    fc_gold_absent = 0  # GPT-OSS CORRECT while gold chunk absent from top-10
    perf = Counter()
    for r in rows:
        g = r.get("gptoss", {})
        j = r.get("jev_claim", {})
        h = r.get("jev_holistic", {})
        gv.append(g.get("verdict", "ERROR"))
        jv.append(derive_policy_verdict(j))
        hv.append((h.get("verdict") or {}).get("verdict", "ERROR"))
        claims = g.get("claims", [])
        if claims and all(c["status"] == "SUPPORTED" and c["quote_verified"]
                          for c in claims):
            qv_all += 1
        if g.get("verdict") == "CORRECT" and not r.get("gold_present"):
            fc_gold_absent += 1
        for c in claims:
            perf[c["status"]] += 1

    lines.append("")
    lines.append("GPT-OSS verdicts:  " + str(Counter(gv)))
    lines.append("Jev P1 verdicts:    " + str(Counter(jv)))
    lines.append("Jev holistic:       " + str(Counter(hv)))
    lines.append("")
    lines.append(f"gold chunk in top-{TOP_K}: "
                 f"{sum(1 for r in rows if r['gold_present'])}/{n} "
                 f"({sum(1 for r in rows if r['gold_present'])/n:.1%})")
    lines.append(f"cases with all claims quote-verified SUPPORTED: "
                 f"{qv_all}/{n} ({qv_all/n:.1%})")
    lines.append(f"GPT-OSS CORRECT while gold absent (tripwire count): "
                 f"{fc_gold_absent}")
    lines.append("GPT-OSS per-claim perf: " + str(dict(perf)))

    agree = sum(1 for a, b in zip(gv, jv) if a == b)
    lines.append(f"\nGPT-OSS vs Jev-P1 verdict agreement: {agree}/{n} "
                 f"({agree/n:.1%})")

    # per-category
    cats = sorted({r["category"] for r in rows})
    lines.append("\nPer-category (n | gold-present | qv-all | gptoss CORRECT | "
                 "Jev-P1 CORRECT):")
    for c in cats:
        sub = [r for r in rows if r["category"] == c]
        sub_g = [r.get("gptoss", {}).get("verdict") for r in sub]
        sub_j = [derive_policy_verdict(r.get("jev_claim", {})) for r in sub]
        sub_qv = [r for r in sub
                  if r.get("gptoss", {}).get("claims")
                  and all(x["status"] == "SUPPORTED" and x["quote_verified"]
                          for x in r["gptoss"]["claims"])]
        lines.append(
            f"  {c:<24} n={len(sub):<3} gold={sum(1 for r in sub if r['gold_present']):>2} "
            f"qv={len(sub_qv):>2} gptoss-CORRECT={sum(1 for v in sub_g if v=='CORRECT'):>2} "
            f"jev-CORRECT={sum(1 for v in sub_j if v=='CORRECT'):>2}"
        )

    # gold-present vs gold-absent splits
    lines.append("\nSplit by gold presence (gptoss CORRECT | Jev-CORRECT | qv-all):")
    for present in (True, False):
        sub = [r for r in rows if r["gold_present"] == present]
        sub_g = [r.get("gptoss", {}).get("verdict") for r in sub]
        sub_j = [derive_policy_verdict(r.get("jev_claim", {})) for r in sub]
        sub_qv = [r for r in sub
                  if r.get("gptoss", {}).get("claims")
                  and all(x["status"] == "SUPPORTED" and x["quote_verified"]
                          for x in r["gptoss"]["claims"])]
        lines.append(
            f"  gold_present={str(present):<5} n={len(sub):<3} "
            f"gptoss-CORRECT={sum(1 for v in sub_g if v=='CORRECT'):>2} "
            f"jev-CORRECT={sum(1 for v in sub_j if v=='CORRECT'):>2} "
            f"qv-all={len(sub_qv):>2}"
        )

    # total latency / cost
    gpt_lat = [r["gptoss"].get("latency_s", 0) for r in rows]
    jev_lat = [r["jev_claim"].get("latency_s", 0) for r in rows]
    hol_lat = [r["jev_holistic"].get("latency_s", 0) for r in rows]
    jev_cost = sum(
        (r["jev_claim"].get("meta", {}) or {}).get("cost_usd") or 0
        for r in rows
    )
    hol_cost = sum(
        (r["jev_holistic"].get("meta", {}) or {}).get("cost_usd") or 0
        for r in rows
    )
    lines.append("")
    lines.append(f"GPT-OSS latency: avg {sum(gpt_lat)/n*1000:.0f}ms "
                 f"total {sum(gpt_lat):.1f}s")
    lines.append(f"Jev claim latency: avg {sum(jev_lat)/n*1000:.0f}ms "
                 f"(holistic avg {sum(hol_lat)/n*1000:.0f}ms)")
    lines.append(f"Jev est. cost: claim ${jev_cost:.5f} + holistic "
                 f"${hol_cost:.5f} (all 43 cases)")

    if detail:
        lines.append("\n" + "=" * 78)
        lines.append("PER-CASE")
        for r in rows:
            g = r.get("gptoss", {})
            j = r.get("jev_claim", {})
            h = r.get("jev_holistic", {})
            jp = derive_policy_verdict(j)
            hv = (h.get("verdict") or {}).get("verdict", "ERR")
            qv = "yv" if all(
                c["status"] == "SUPPORTED" and c["quote_verified"]
                for c in g.get("claims", [])
            ) else "--"
            lines.append(
                f"{r['cid']:<8} gp={int(r['gold_present'])}{('@'+str(r['gold_rank'])) if r['gold_rank'] is not None else '':<3} "
                f"g={g.get('verdict','?'):<12} j={jp:<12} h={hv:<12} qv={qv:<2} "
                f"({r['category']}/{r['difficulty']})"
            )
    return "\n".join(lines)


async def main(detail: bool = False, pace_s: float = 0.0):
    model_name = os.getenv("STAGE_DOC_GRADING_MODEL", "groq:openai/gpt-oss-120b")
    os.environ["STAGE_DOC_GRADING_MODEL"] = model_name

    import time

    import claim_evaluator  # noqa: F401 (import gate)
    from jev_adapter import JevClient
    from model_router import ModelRouter

    router = ModelRouter()
    client = JevClient()

    questions = load_answerable()
    cid_map = build_chunk_id_map()
    print(f"Model: {model_name} | answerable cases: {len(questions)} "
          f"| chunk-id map: {len(cid_map)}")

    rows: List[Dict[str, Any]] = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['id']} ...", flush=True)
        rows.append(await run_case(
            router, client, q, cid_map, model_name
        ))
        if pace_s > 0:
            time.sleep(pace_s)

    print("\n" + format_report(rows, detail=detail))

    dest = ROOT / "evaluation" / "results" / (
        "books_claim_benchmark_gptoss_jev_2026-09-18.json"
    )
    dest.write_text(
        json.dumps(
            {"model": model_name, "top_k": TOP_K, "rows": rows},
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\nCaptured: {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", action="store_true",
                    help="print per-case table")
    ap.add_argument("--model", default="groq:openai/gpt-oss-120b")
    ap.add_argument("--pace", type=float, default=0.0,
                    help="seconds to pause between cases (Groq TPM headroom)")
    args = ap.parse_args()
    asyncio.run(main(detail=args.detail, pace_s=args.pace))