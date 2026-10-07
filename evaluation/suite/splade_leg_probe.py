"""SPLADE leg probe: does a learned-sparse leg recover multi-anchor co-location?

PRE-REGISTERED 2026-10-06, before any result was observed. Branch: test.
Zero API cost. CPU only. No production code is modified.

------------------------------------------------------------------------------
PRE-REGISTRATION
------------------------------------------------------------------------------
QUESTION.
  Production retrieval is hybrid BM25 + dense(bge-small-en-v1.5) fused with RRF.
  EVALUATION.md 8.14 found the residual misses are DENSE-leg misses: 0 of 4 lost
  gold anchors had any dense rank inside the graded window (mean dense rank 28.7).
  8.20 found fusion weighting is inert. 8.16 found chunk geometry is inert.
  The open lever is therefore a better LEXICAL/EXPANDED leg, not better fusion.

  SPLADE (Sajjadi et al., ACL 2022) produces sparse term-weight vectors via the
  MLM head: log1p(ReLU(logits)), max-pooled over tokens. It preserves exact term
  identity AND adds learned expansion, so it is the right-shaped tool for a
  dense-leg recall failure.

HYPOTHESES (fixed before running).
  H1  SPLADE-only evidence-group coverage  > production 0.7519
  H2  some SPLADE fusion arm               > production 0.7519 by the pass margin
  H3  some SPLADE arm recovers >= 1 fact whose anchors are absent from both
      production legs' top-60 candidate pools in this 44-case harness.

DECISION BARS (fixed before running; all must hold to declare a win).
  B1  VALIDITY GATE. The reimplemented dense+BM25 RRF must reproduce the frozen
      production numbers (R@12 0.7292, EGC 0.7519) to within 1e-4. If it does
      not, the harness disagrees with production and every other arm is
      uninterpretable. ABORT, do not reinterpret.
  B2  PRIMARY MARGIN. Best SPLADE arm beats production EGC by >= +0.050.
      This is a descriptive bar, not a significance test; with 44 cases it
      corresponds to ~2.2 case-equivalents. It cannot be translated into
      "7 anchors" (a different denominator).
  B3  PRE-RESULT CORRECTION. The original bar required wins on >=60% of all
      44 cases. Frozen baseline EGC is already 1.0 for 31 cases, so the
      maximum possible win rate was 13/44=29.5%. Corrected before inspecting
      any SPLADE scores: require gains on >=60% of the 13 improvable cases
      (baseline EGC<1), ties counted as non-wins.
  B4  SPLIT-HALF STABILITY. That arm improves EGC on BOTH halves of a
      deterministic SHA-256 split (there is no held-out split; this is the
      mitigation, not a fix).
  B5  NO RECALL REGRESSION. R@12 does not fall by more than 0.020.

A WIN = B1 AND B2 AND B3 AND B4 AND B5.
Anything less is recorded as a NEGATIVE result. "No gain" is a valid and
expected outcome; it does not invalidate the experiment.

ARMS (7).
  dense_only, bm25_only, splade_only,
  rrf_dense_bm25   <- production, doubles as the B1 gate
  rrf_dense_splade, rrf_bm25_splade, rrf_dense_bm25_splade

METRICS. Byte-identical to evaluation/suite/retrieval_metrics_k12.py, so the
numbers are directly comparable to the frozen baseline. Relevance is
chunk-grounded via gold_chunk_pos; evidence-group coverage is computed over
fact_anchors[].anchors[].chunk_position.

FUSION. Production uses rrf_k=60 UNWEIGHTED 1/(60+rank+1), per
retrieval.py::_rrf_fusion. Reproduced exactly, including the BM25 score>0
filter (a sparse leg padded with zero-score chunks collects phantom RRF credit).

KNOWN CAVEATS, recorded before running.
  - SPLADE checkpoints truncate at max_len=256 tokens; long chunks lose tail.
  - No SPLADE hyperparameter is tuned, so overfitting risk is low, but there is
    still no held-out split. B4 is a mitigation only.
  - n=44 cases. Any EGC difference below ~0.05 is inside the noise floor B2 uses.
  - Per D1b, NO retrieval metric significantly predicts answer quality
    (best r=0.23, p=0.13). This probe can move retrieval metrics only. A win
    here does NOT license a claim about answers.
------------------------------------------------------------------------------
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUT = ROOT / "evaluation" / "results" / "splade_leg_probe.json"
K = 12
CAND = 60
RRF_K = 60

SPLADE_MODEL = "prithivida/Splade_PP_en_v1"
MAX_LEN = 256
BATCH = 16
TOP_TERMS = 512
CACHE = ROOT / "evaluation" / "results" / "_splade_matrix.npz"

FROZEN = {"recall_at_12": 0.7292, "evidence_group_coverage": 0.7519,
          "reciprocal_rank": 0.5002, "precision_at_12": 0.0833}

BARS = {
    "B2_primary_margin": 0.050,
    "B3_improvable_case_win_rate": 0.60,
    "B5_max_recall_regression": 0.020,
    "B1_tolerance": 1e-4,
}


def metrics_for(retrieved_positions, gold_pos, fact_anchors):
    """Byte-identical semantics to retrieval_metrics_k12.py."""
    retrieved = list(retrieved_positions)
    rel = [p for p in retrieved if p in gold_pos]
    recall = len(rel) / len(gold_pos) if gold_pos else 0.0
    prec = len(rel) / K
    first = None
    for i, p in enumerate(retrieved, 1):
        if p in gold_pos:
            first = i
            break
    rr = 1.0 / first if first else 0.0
    covered = 0
    rset = set(retrieved)
    for fact in fact_anchors:
        if {a["chunk_position"] for a in fact.get("anchors", [])} & rset:
            covered += 1
    egc = covered / len(fact_anchors) if fact_anchors else 0.0
    return {"recall_at_12": recall, "precision_at_12": prec,
            "reciprocal_rank": rr, "evidence_group_coverage": egc,
            "relevant_retrieved": len(rel)}


def rrf(legs, limit=K):
    """Production fusion: unweighted 1/(60+rank+1) per leg, summed by position."""
    scores = {}
    for ranked in legs:
        for rank, pos in enumerate(ranked):
            scores[pos] = scores.get(pos, 0.0) + 1.0 / (RRF_K + rank + 1)
    order = sorted(scores.items(), key=lambda kv: -kv[1])
    return [p for p, _ in order[:limit]], scores


def main() -> None:
    t0 = time.time()
    import numpy as np
    import scipy.sparse as sp
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    from graph import hybrid_retriever, all_chunks
    from retrieval import get_doc_hash, tokenize_text

    print("PRE-REGISTERED bars: %s" % json.dumps(BARS))
    print("SPLADE model: %s  max_len=%d  top_terms=%d" % (SPLADE_MODEL, MAX_LEN, TOP_TERMS))
    print("-" * 72)

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    items = [q for q in data["questions"] if q["category"] != "unanswerable"]
    print("cases: %d answerable   chunks: %d" % (len(items), len(all_chunks)))

    pos_by_hash = {get_doc_hash(d): i for i, d in enumerate(all_chunks)}

    # ---------- B1 GATE: production path, untouched ----------
    prod_top12, prod_metrics = {}, {}
    for it in items:
        docs = hybrid_retriever.hybrid_search(it["question"], k=K)
        pos = [pos_by_hash.get(get_doc_hash(d)) for d in docs]
        pos = [p for p in pos if p is not None]
        prod_top12[it["id"]] = pos
        prod_metrics[it["id"]] = metrics_for(
            pos, set(it.get("gold_chunk_pos", [])), it.get("fact_anchors", []))

    n = len(prod_metrics)
    prod_avg = {k: sum(m[k] for m in prod_metrics.values()) / n
                for k in ("recall_at_12", "precision_at_12", "reciprocal_rank",
                          "evidence_group_coverage")}
    print("\nB1 VALIDITY GATE (production path, direct call)")
    print("  %-26s %9s %9s" % ("metric", "measured", "frozen"))
    ok = True
    for k, want in FROZEN.items():
        got = prod_avg[k]
        agree = abs(got - want) <= BARS["B1_tolerance"]
        ok &= agree
        print("  %-26s %9.4f %9.4f  %s" % (k, got, want, "OK" if agree else "MISMATCH"))
    if not ok:
        print("\nB1 FAILED -> ABORT. Harness disagrees with production; other arms "
              "would be uninterpretable.")
        return 1
    print("  B1 PASSED")

    # ---------- leg rankings (shared across all arms) ----------
    print("\nbuilding per-leg rankings (dense / bm25 via production objects)...")
    dense60, bm25_60 = {}, {}
    for it in items:
        q = it["question"]
        dres = hybrid_retriever.vector_store.similarity_search_with_score(q, k=CAND)
        dense60[it["id"]] = [pos_by_hash.get(get_doc_hash(d)) for d, _ in dres]
        dense60[it["id"]] = [p for p in dense60[it["id"]] if p is not None]
        scores = hybrid_retriever.bm25.get_scores(tokenize_text(q))
        bm25_60[it["id"]] = [i for i, _ in hybrid_retriever._sparse_ranked(scores, CAND)]

    reimpl = {i: rrf([dense60[i][:K], bm25_60[i][:K]])[0] for i in prod_top12}
    same = sum(1 for i in prod_top12 if reimpl[i] == prod_top12[i])
    print("  reimplementation agreement with production: %d/%d cases identical"
          % (same, len(prod_top12)))
    if same != len(prod_top12):
        print("  B1 FAILED -> ABORT. Per-case rankings disagree with production.")
        return 1

    manifest = json.loads((ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig"))
    extra_queries = [(c["case_id"], c["question"]) for c in manifest["cases"]
                     if c["case_id"] not in dense60]
    for cid, question in extra_queries:
        docs = hybrid_retriever.vector_store.similarity_search_with_score(question, k=CAND)
        dense60[cid] = [pos_by_hash[get_doc_hash(d)] for d, _ in docs]
        scores = hybrid_retriever.bm25.get_scores(tokenize_text(question))
        bm25_60[cid] = [i for i, _ in hybrid_retriever._sparse_ranked(scores, CAND)]

    # ---------- SPLADE index ----------
    print("loading SPLADE (%s)..." % SPLADE_MODEL)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    tok = AutoTokenizer.from_pretrained(SPLADE_MODEL)
    model = AutoModelForMaskedLM.from_pretrained(SPLADE_MODEL).eval()

    @torch.no_grad()
    def encode(texts):
        outs = []
        for i in range(0, len(texts), BATCH):
            enc = tok(texts[i:i + BATCH], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt")
            lg = model(**enc).logits
            v = torch.log1p(torch.relu(lg)) * enc["attention_mask"].unsqueeze(-1)
            v, _ = torch.max(v, dim=1)
            outs.append(v.numpy())
        return np.concatenate(outs, 0)

    print("encoding %d chunks (checkpointed to %s)..." % (len(all_chunks), CACHE.name))
    te = time.time()
    signature = hashlib.sha256("".join(get_doc_hash(d) for d in all_chunks).encode()).hexdigest()
    if CACHE.exists():
        with np.load(CACHE) as z:
            if str(z["signature"]) != signature or str(z["model"]) != SPLADE_MODEL or int(z["max_len"]) != MAX_LEN or int(z["top_terms"]) != TOP_TERMS:
                raise ValueError("SPLADE cache does not match this corpus and model")
            rows, cols, vals, vocab = z["rows"], z["cols"], z["vals"], int(z["vocab"])
        print("  loaded cached sparse matrix")
    else:
        parts = []
        for start in range(0, len(all_chunks), 256):
            part = CACHE.with_name("%s_%03d.npz" % (CACHE.stem, start // 256))
            if part.exists():
                with np.load(part) as z:
                    if str(z["signature"]) != signature or str(z["model"]) != SPLADE_MODEL or int(z["max_len"]) != MAX_LEN or int(z["top_terms"]) != TOP_TERMS:
                        raise ValueError("SPLADE checkpoint does not match this corpus and model")
                    rows, cols, vals, vocab = z["rows"], z["cols"], z["vals"], int(z["vocab"])
            else:
                D = encode([d.page_content for d in all_chunks[start:start + 256]])
                vocab = D.shape[1]
                rr, cc, vv = [], [], []
                for offset, row in enumerate(D):
                    nz = np.flatnonzero(row)
                    if nz.size > TOP_TERMS:
                        nz = nz[np.argpartition(row[nz], -TOP_TERMS)[-TOP_TERMS:]]
                    rr.append(np.full(nz.size, start + offset, dtype=np.int32))
                    cc.append(nz.astype(np.int32))
                    vv.append(row[nz].astype(np.float32))
                rows, cols, vals = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv)
                np.savez_compressed(part, rows=rows, cols=cols, vals=vals, vocab=vocab,
                                    signature=signature, model=SPLADE_MODEL, max_len=MAX_LEN,
                                    top_terms=TOP_TERMS)
            parts.append((rows, cols, vals))
            print("  %d/%d chunks checkpointed in %.0fs" %
                  (min(start + 256, len(all_chunks)), len(all_chunks), time.time() - te), flush=True)
        rows = np.concatenate([r for r, _, _ in parts])
        cols = np.concatenate([c for _, c, _ in parts])
        vals = np.concatenate([v for _, _, v in parts])
        np.savez_compressed(CACHE, rows=rows, cols=cols, vals=vals, vocab=vocab,
                            signature=signature, model=SPLADE_MODEL, max_len=MAX_LEN,
                            top_terms=TOP_TERMS)
        for start in range(0, len(all_chunks), 256):
            CACHE.with_name("%s_%03d.npz" % (CACHE.stem, start // 256)).unlink()
    print("  chunks encoded in %.1fs" % (time.time() - te))
    mat = sp.csr_matrix((vals, (rows, cols)), shape=(len(all_chunks), vocab))
    print("  sparse matrix %s  nnz=%d  (%.1f%% dense)"
          % (mat.shape, mat.nnz, 100 * mat.nnz / (mat.shape[0] * mat.shape[1])))

    query_pairs = [(it["id"], it["question"]) for it in items] + extra_queries
    print("encoding %d queries..." % len(query_pairs))
    Q = encode([q for _, q in query_pairs])
    qmat = sp.csr_matrix(Q)

    splade60 = {}
    for r, (cid, _) in enumerate(query_pairs):
        sc = np.asarray((qmat[r] @ mat.T).todense()).ravel()
        top = np.argpartition(-sc, CAND)[:CAND]
        top = top[np.argsort(-sc[top])]
        splade60[cid] = [int(p) for p in top if sc[p] > 0.0]

    # ---------- arms ----------
    arms = {
        "dense_only":            lambda i: dense60[i][:K],
        "bm25_only":             lambda i: bm25_60[i][:K],
        "splade_only":           lambda i: splade60[i][:K],
        "rrf_dense_bm25":        lambda i: rrf([dense60[i][:K], bm25_60[i][:K]])[0],
        "rrf_dense_splade":      lambda i: rrf([dense60[i][:K], splade60[i][:K]])[0],
        "rrf_bm25_splade":       lambda i: rrf([bm25_60[i][:K], splade60[i][:K]])[0],
        "rrf_dense_bm25_splade": lambda i: rrf([dense60[i][:K], bm25_60[i][:K], splade60[i][:K]])[0],
    }

    ids = sorted(prod_top12, key=lambda i: hashlib.sha256(i.encode()).digest())
    halves = {"A": ids[:len(ids) // 2], "B": ids[len(ids) // 2:]}

    results, per_case_all = {}, {}
    for name, fn in arms.items():
        pc, by_cat = {}, {}
        for it in items:
            cid = it["id"]
            pos = fn(cid)
            m = metrics_for(pos, set(it.get("gold_chunk_pos", [])), it.get("fact_anchors", []))
            m["category"] = it["category"]
            pc[cid] = m
            c = by_cat.setdefault(it["category"], {"n": 0, "egc": 0.0, "r": 0.0})
            c["n"] += 1
            c["egc"] += m["evidence_group_coverage"]
            c["r"] += m["recall_at_12"]
        avg = {k: sum(m[k] for m in pc.values()) / len(pc)
               for k in ("recall_at_12", "precision_at_12", "reciprocal_rank",
                         "evidence_group_coverage")}
        results[name] = {
            "overall": {k: round(v, 4) for k, v in avg.items()},
            "split_half_egc": {h: round(sum(pc[i]["evidence_group_coverage"] for i in ids)
                                       / len(ids), 4) for h, ids in halves.items()},
            "by_category": {c: {"n": v["n"], "egc": round(v["egc"] / v["n"], 4),
                                "r_at_12": round(v["r"] / v["n"], 4)}
                            for c, v in sorted(by_cat.items())},
        }
        per_case_all[name] = pc

    base_egc = results["rrf_dense_bm25"]["overall"]["evidence_group_coverage"]
    base_r = results["rrf_dense_bm25"]["overall"]["recall_at_12"]

    print("\n" + "=" * 88)
    print("%-26s %8s %8s %8s %8s | %7s %7s" % ("arm", "R@12", "P@12", "MRR", "EGC", "EGC-A", "EGC-B"))
    print("-" * 88)
    for name in arms:
        o = results[name]["overall"]
        s = results[name]["split_half_egc"]
        star = " <- production" if name == "rrf_dense_bm25" else ""
        print("%-26s %8.4f %8.4f %8.4f %8.4f | %7.4f %7.4f%s"
              % (name, o["recall_at_12"], o["precision_at_12"], o["reciprocal_rank"],
                 o["evidence_group_coverage"], s["A"], s["B"], star))
    print("=" * 88)

    # ---------- evaluate bars ----------
    verdicts = {}
    best = None
    for name in arms:
        if name == "rrf_dense_bm25":
            continue
        o = results[name]["overall"]
        d_egc = o["evidence_group_coverage"] - base_egc
        eligible = [i for i in prod_top12
                    if per_case_all["rrf_dense_bm25"][i]["evidence_group_coverage"] < 1]
        wins = sum(1 for i in eligible
                   if per_case_all[name][i]["evidence_group_coverage"]
                   > per_case_all["rrf_dense_bm25"][i]["evidence_group_coverage"])
        win_rate = wins / len(eligible)
        sh = results[name]["split_half_egc"]
        reg = base_r - o["recall_at_12"]
        v = {
            "delta_egc": round(d_egc, 4),
            "B2_margin>=0.05": d_egc >= BARS["B2_primary_margin"],
            "wins_in_improvable_cases": wins,
            "improvable_cases": len(eligible),
            "win_rate": round(win_rate, 4),
            "B3_winrate>=0.60": win_rate >= BARS["B3_improvable_case_win_rate"],
            "B4_both_halves_improve": sh["A"] > results["rrf_dense_bm25"]["split_half_egc"]["A"]
                                     and sh["B"] > results["rrf_dense_bm25"]["split_half_egc"]["B"],
            "B5_no_recall_regression": reg <= BARS["B5_max_recall_regression"],
            "recall_delta": round(-reg, 4),
        }
        v["WIN"] = all([v["B2_margin>=0.05"], v["B3_winrate>=0.60"],
                        v["B4_both_halves_improve"], v["B5_no_recall_regression"]])
        verdicts[name] = v
        if best is None or v["delta_egc"] > best[1]:
            best = (name, v["delta_egc"])

    print("\nBAR EVALUATION (production EGC=%.4f)" % base_egc)
    print("%-26s %9s %7s %8s %6s %6s %5s" % ("arm", "dEGC", "winrate", "regress", "B2", "B3+4+5", "WIN"))
    for name, v in verdicts.items():
        print("%-26s %+9.4f %7.3f %+8.4f %6s %9s %5s"
              % (name, v["delta_egc"], v["win_rate"], v["recall_delta"],
                 "Y" if v["B2_margin>=0.05"] else "n",
                 "Y" if (v["B3_winrate>=0.60"] and v["B4_both_halves_improve"]
                         and v["B5_no_recall_regression"]) else "n",
                 "WIN" if v["WIN"] else "-"))

    # ---------- H3: recall-failure recovery ----------
    unseen = []
    for it in items:
        cid = it["id"]
        pool = set(dense60[cid]) | set(bm25_60[cid])
        for idx, fact in enumerate(it.get("fact_anchors", [])):
            anchors = {a["chunk_position"] for a in fact.get("anchors", [])}
            if anchors and anchors.isdisjoint(pool):
                unseen.append((cid, idx, anchors))
    print("\nH3 facts absent from both production top-60 pools: %d" % len(unseen))
    recovered = {}
    for name, fn in arms.items():
        found = ["%s:%d" % (cid, idx) for cid, idx, anchors in unseen
                 if anchors & set(fn(cid))]
        recovered[name] = found
        print("  %-26s %d facts recovered %s" % (name, len(found), found))

    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
    from chunk_geometry_sweep import remine_anchors
    anchors, diag = remine_anchors(manifest, all_chunks)
    answerable_ids = {it["id"] for it in items}
    historical = {}
    legacy_arms = {
        "production_pool60": lambda cid: rrf([dense60[cid], bm25_60[cid]])[0],
        "splade_only_pool60": lambda cid: splade60[cid][:K],
        "three_way_pool60": lambda cid: rrf([dense60[cid], bm25_60[cid], splade60[cid]])[0],
    }
    for name, ranked in legacy_arms.items():
        windows = {c["case_id"]: ranked(c["case_id"]) for c in manifest["cases"]}
        hit = total = multi_hit = multi_total = facts_hit = facts_total = 0
        for info in anchors.values():
            cid = info["case_id"]
            selected = set(windows[cid])
            sets = info["sets"]
            hit += sum(bool(s & selected) for s in sets)
            total += len(sets)
            all_present = all(s & selected for s in sets)
            if info["multi"]:
                multi_total += 1
                multi_hit += all_present
            if cid in answerable_ids:
                facts_total += 1
                facts_hit += all_present
        historical[name] = {
            "anchor_recall": round(hit / total, 4), "anchors_hit": hit,
            "anchors_total": total, "multi_anchor_cooccurrence": round(multi_hit / multi_total, 4),
            "multi_hit": multi_hit, "multi_total": multi_total,
            "all_anchor_answerable_fact_recall": round(facts_hit / facts_total, 4),
            "answerable_facts_hit": facts_hit, "answerable_facts_total": facts_total,
            "mean_window_chars": round(sum(sum(len(all_chunks[p].page_content) for p in window)
                                           for window in windows.values()) / len(windows)),
        }
    base = historical["production_pool60"]
    historical_valid = (base["anchors_total"] == 140 and base["multi_total"] == 14
                        and abs(base["anchor_recall"] - 0.6571) < 0.0001
                        and abs(base["multi_anchor_cooccurrence"] - 0.1429) < 0.0001)
    print("\nPOST-HOC crosswalk to historical 60-per-leg, 12-window metrics:")
    for name, row in historical.items():
        print("  %-24s anchorR=%d/%d multi=%d/%d all-fact=%d/%d chars=%d" %
              (name, row["anchors_hit"], row["anchors_total"], row["multi_hit"],
               row["multi_total"], row["answerable_facts_hit"], row["answerable_facts_total"],
               row["mean_window_chars"]))
    print("  historical baseline reproduced: %s; anchor resolution: %d/%d" %
          (historical_valid, diag["n_resolved"], diag["n_anchor_spans"]))

    uuid_anchor = {}
    for name, ranked in legacy_arms.items():
        fact_hit = fact_total = case_hit = 0
        for it in items:
            window = set(ranked(it["id"]))
            covered = []
            for fact in it.get("fact_anchors", []):
                positions = {a["chunk_position"] for a in fact.get("anchors", [])}
                covered.append(bool(positions) and positions <= window)
            fact_hit += sum(covered)
            fact_total += len(covered)
            case_hit += bool(covered) and all(covered)
        uuid_anchor[name] = {"facts_hit": fact_hit, "facts_total": fact_total,
                             "cases_fully_covered": case_hit, "cases_total": len(items)}
    uuid_valid = (uuid_anchor["production_pool60"]["facts_hit"] == 82 and
                  uuid_anchor["production_pool60"]["facts_total"] == 110 and
                  uuid_anchor["production_pool60"]["cases_fully_covered"] == 31)
    print("  UUID-anchor baseline reproduced: %s" % uuid_valid)
    for name, row in uuid_anchor.items():
        print("  %-24s all-anchors=%d/%d cases-full=%d/%d" %
              (name, row["facts_hit"], row["facts_total"],
               row["cases_fully_covered"], row["cases_total"]))

    OUT.write_text(json.dumps({
        "pre_registered": True,
        "model": SPLADE_MODEL, "max_len": MAX_LEN, "top_terms": TOP_TERMS,
        "k": K, "candidates": CAND, "rrf_k": RRF_K,
        "frozen_baseline": FROZEN, "bars": BARS,
        "b1_gate_passed": True,
        "n_cases": n, "n_chunks": len(all_chunks),
        "arms": results, "verdicts": verdicts,
        "per_case": per_case_all,
        "h3_unseen_fact_count": len(unseen), "h3_recovered": recovered,
        "post_hoc_historical_crosswalk": historical,
        "historical_crosswalk_valid": historical_valid,
        "post_hoc_uuid_all_anchor": uuid_anchor,
        "uuid_anchor_crosswalk_valid": uuid_valid,
        "production_measured": results["rrf_dense_bm25"]["overall"],
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=1), encoding="utf-8")
    print("\nwrote %s   (%.0fs total)" % (OUT, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())