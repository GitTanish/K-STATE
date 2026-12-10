"""Bootstrap the held-out confirmatory set (EVALUATION.md 8.60 decision).

Three sections, each verified before anything is written:

  NEG-SWAP  12 typed mutations of verified manifest anchor spans - entity /
            condition / bound / attribution swaps - each mutant verified absent
            from BOTH corpora (PDF pages via source_search AND the chunk corpus),
            the unmutated span verified present in the chunk corpus it was
            authored in (mutation_negatives.py method, fresh mutator families +
            dedup against the 42 consumed dev mutants).
  NEG-GAP   8+ authored post-2016 topics: every absent term 0 hits in ALL THREE
            books (source_search normalisation), adjacent terms present, plus
            the top retrieved chunk as the adjacency anchor (n001-n006 format).
            Topics are disjoint from every consumed pool (t001-t030, v001-v044,
            g077-g082, n001-n006).
  POS-29    29 answerable candidates stratified over book1/2/3 chunks disjoint
            from every books_v2 gold_chunk_id AND every manifest anchor chunk.
            Drafted by NIM gpt-oss-20b; every gold anchor must be a verbatim
            substring of its chunk (exact stored span) or the candidate drops.

Outputs (the single human review sitting consumes these):
  evaluation/datasets/heldout_candidates_2026-10-17.json
  evaluation/datasets/heldout_candidates_2026-10-17.md

Run: .venv/Scripts/python.exe evaluation/suite/bootstrap_heldout.py [--neg-only]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

R = ROOT / "evaluation" / "results"
D = ROOT / "evaluation" / "datasets"
OUT_JSON = D / "heldout_candidates_2026-10-17.json"
OUT_MD = D / "heldout_candidates_2026-10-17.md"

from source_search import load as ss_load, _norm  # noqa: E402

BOOKS = ss_load()
CBOOK = {k: _norm("\n".join(v["pages"])).lower() for k, v in BOOKS.items()}
ALL = " || ".join(CBOOK.values())


def fold(s: str) -> str:
    return " ".join(s.split()).lower()


def in_corpus(s: str) -> bool:
    t = fold(s)
    return len(t) >= 12 and t in ALL


def load_chunk_corpus() -> str:
    """Chunk-verbatim corpus: anchors are authored in this representation, so
    span-presence must be checked here, while absence must hold in BOTH here and
    the PDF-page corpus (union covers both representations)."""
    import pickle

    chunks = pickle.load(open(ROOT / "chunks.pkl", "rb"))
    return " || ".join(fold(d.page_content) for d in chunks)


CHUNKALL: str | None = None


def in_chunks(s: str) -> bool:
    global CHUNKALL
    if CHUNKALL is None:
        CHUNKALL = load_chunk_corpus()
    t = fold(s)
    return len(t) >= 12 and t in CHUNKALL


def mutant_absent(s: str) -> bool:
    return not in_chunks(s) and not in_corpus(s)


def book_counts(term: str) -> dict:
    t = fold(term)
    return {b: CBOOK[b].count(t) for b in CBOOK}


# --------------------------------------------------------- NEG-SWAP (12)
# Fresh mutator families. Pairs overlap with consumed vocab pairs only where the
# resulting exact mutant text cannot (dedup below checks the consumed set).
MUT_PAIRS = {
    "entity": [
        ("batch normalization", "layer normalization"),
        ("sigmoid", "softmax"),
        ("mean squared error", "cross-entropy"),
        ("principal component analysis", "independent component analysis"),
        ("maximum likelihood", "maximum a posteriori"),
        ("gradient descent", "Newton's method"),
        ("variance", "entropy"),
        ("Euclidean distance", "Manhattan distance"),
        ("Gaussian", "Laplace"),
        ("eigenvalue", "singular value"),
    ],
    "condition": [
        ("convex", "non-convex"),
        ("linear", "nonlinear"),
        ("dense", "sparse"),
        ("independent", "dependent"),
        ("finite", "infinite"),
        ("supervised", "unsupervised"),
        ("continuous", "discrete"),
        ("symmetric", "asymmetric"),
    ],
    "bound": [
        ("at most", "at least"),
        ("upper bound", "lower bound"),
        ("maximum", "minimum"),
        ("greater than", "less than"),
        ("positive definite", "negative definite"),
    ],
}
AUTHORS = [("bishop", "Gerón"), ("geron", "Bishop"), ("goodfellow", "Bishop"),
           ("bishop", "Goodfellow"), ("geron", "Goodfellow"), ("goodfellow", "Gerón")]
BOOKMAP = [("book1", "book3"), ("book3", "book1"), ("book2", "book3"),
           ("book3", "book2"), ("book1", "book2"), ("book2", "book1")]
QUOTA = {"entity": 4, "condition": 4, "bound": 2, "attribution": 2}


def apply_pairs(span: str, pairs) -> list:
    out = []
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):  # bidirectional: doubles candidate supply
            pat = re.compile(rf"\b{re.escape(x)}\b", re.I)
            if pat.search(span):
                out.append((pat.sub(y, span, count=1), f"{x}->{y}"))
    return out


def build_swaps(consumed: set) -> list:
    man = json.loads((D / "fact_manifest.json").read_text(encoding="utf-8"))
    anchors = []
    for case in man["cases"]:
        for fact in case["required_facts"]:
            for a in fact.get("gold_anchors") or []:
                t = a.get("anchor_text") or ""
                if len(fold(t)) < 40 or t.startswith("["):
                    continue
                anchors.append((case["case_id"], fact["fact_id"], t, a))
    print(f"  anchor spans considered: {len(anchors)}")

    kept, seen = [], {fold(c) for c in consumed}
    got = {k: 0 for k in QUOTA}
    for cid, fid, span, a in anchors:
        if not in_chunks(span):
            continue
        for family, pairs in MUT_PAIRS.items():
            if got[family] >= QUOTA[family]:
                continue
            for mutated, what in apply_pairs(span, pairs):
                key = fold(mutated)
                if key in seen or not mutant_absent(mutated):
                    continue
                seen.add(key)
                got[family] += 1
                kept.append({
                    "case_id": f"hs{len(kept):03d}",
                    "answerability": "unanswerable",
                    "class": "mutation-swap",
                    "mutation": family,
                    "what": what,
                    "judged_claim": mutated,
                    "expected_evidence": span,
                    "source_book": a.get("source"),
                    "source_page": a.get("page"),
                    "chunk_id": a.get("chunk_id"),
                    "derived_from": f"{cid}/{fid}",
                })
                break
        if got["attribution"] < QUOTA["attribution"]:
            low = span.lower()
            for authors in (AUTHORS, BOOKMAP):
                fired = False
                for x, y in authors:
                    if re.search(rf"\b{re.escape(x)}\b", low):
                        mutated = re.sub(rf"\b{re.escape(x)}\b", y, span, count=1, flags=re.I)
                        key = fold(mutated)
                        if key in seen or in_corpus(mutated):
                            continue
                        seen.add(key)
                        got["attribution"] += 1
                        kept.append({
                            "case_id": f"hs{len(kept):03d}",
                            "answerability": "unanswerable",
                            "class": "mutation-swap",
                            "mutation": "attribution",
                            "what": f"{x}->{y}",
                            "judged_claim": mutated,
                            "expected_evidence": span,
                            "source_book": a.get("source"),
                            "source_page": a.get("page"),
                            "chunk_id": a.get("chunk_id"),
                            "derived_from": f"{cid}/{fid}",
                        })
                        fired = True
                        break
                if fired:
                    break
        if all(got[k] >= QUOTA[k] for k in QUOTA):
            break
    if len(kept) < 12:  # fallback: any family, one mutant per anchor
        for cid, fid, span, a in anchors:
            if len(kept) >= 12:
                break
            if not in_chunks(span):
                continue
            for family, pairs in MUT_PAIRS.items():
                fired = False
                for mutated, what in apply_pairs(span, pairs):
                    key = fold(mutated)
                    if key in seen or not mutant_absent(mutated):
                        continue
                    seen.add(key)
                    got[family] += 1
                    kept.append({
                        "case_id": f"hs{len(kept):03d}",
                        "answerability": "unanswerable",
                        "class": "mutation-swap",
                        "mutation": family,
                        "what": what,
                        "judged_claim": mutated,
                        "expected_evidence": span,
                        "source_book": a.get("source"),
                        "source_page": a.get("page"),
                        "chunk_id": a.get("chunk_id"),
                        "derived_from": f"{cid}/{fid}",
                    })
                    fired = True
                    break
                if fired:
                    break
    print(f"  swaps kept by family: {got}")
    for k in kept:
        assert mutant_absent(k["judged_claim"]), f"{k['case_id']} mutant is corpus-true!"
        assert in_chunks(k["expected_evidence"]), f"{k['case_id']} evidence missing!"
    return kept


# --------------------------------------------------------- NEG-GAP (>=8)
# Topics disjoint from every consumed pool (t001-t030, v001-v044, g077-g082,
# n001-n006). Distinctive absent terms; adjacent terms are the retrieval bait.
GAP = [
    ("h001", "How does chain-of-thought prompting improve reasoning in large language models?",
     ["chain-of-thought", "chain of thought"], ["prompting", "reasoning", "few-shot"]),
    ("h002", "How does speculative decoding speed up autoregressive text generation?",
     ["speculative decoding", "draft model"], ["decoding", "autoregressive", "sampling"]),
    ("h003", "How does a mixture-of-depths architecture reduce computation by routing tokens through variable-depth layers?",
     ["mixture-of-depths", "mixture of depths"], ["routing", "transformer", "computation"]),
    ("h004", "How do selective state-space models such as Mamba handle long sequences?",
     ["mamba", "structured state space", "selective state space"], ["recurrent", "sequence", "long-range"]),
    ("h005", "How does PagedAttention manage the key-value cache in high-throughput inference servers?",
     ["paged attention", "pagedattention", "vllm"], ["attention", "memory", "throughput"]),
    ("h006", "How does multi-token prediction change the training objective of a language model?",
     ["multi-token prediction", "multi token prediction"], ["language model", "training", "token"]),
    ("h007", "What is test-time compute scaling and how is it used to improve model outputs?",
     ["test-time compute", "test time compute", "inference-time scaling"], ["inference", "scaling", "compute"]),
    ("h008", "How does constitutional AI use a set of principles to make model outputs harmless?",
     ["constitutional ai", "constitutional approach", "rlaif", "ai feedback"], ["alignment", "harmless", "human feedback"]),
    ("h009", "How can statistical watermarking detect text generated by a language model?",
     ["watermarking", "watermark"], ["generated text", "language model", "detection"]),
    ("h010", "How does function calling let a language model invoke external tools?",
     ["function calling", "toolformer", "tool-augmented"], ["language model", "external tool", "api"]),
    ("h011", "How does model merging combine the weights of independently fine-tuned checkpoints?",
     ["model merging", "task arithmetic", "model soup"], ["fine-tuning", "weights", "checkpoints"]),
    ("h012", "How does ring attention distribute long-context computation across devices?",
     ["ring attention", "context parallelism", "sequence parallelism"], ["attention", "long context", "memory"]),
]


def build_gaps() -> list:
    kept = []
    for uid, question, absent, adjacent in GAP:
        acounts = {t: book_counts(t) for t in absent}
        absent_in_all = all(sum(c.values()) == 0 for c in acounts.values())
        jcounts = {t: book_counts(t) for t in adjacent}
        adjacent_present = any(sum(c.values()) > 0 for c in jcounts.values())
        status = "ABSENT-ALL" if absent_in_all else "PRESENT"
        print(f"  {uid} [{status:>10}] {question[:66]}")
        if absent_in_all and adjacent_present:
            kept.append({
                "case_id": uid,
                "question": question,
                "answerability": "unanswerable",
                "provenance": "authored for the held-out confirmatory set (8.60 decision)",
                "class": "corpus-gap",
                "absent_term_counts": acounts,
                "adjacent_term_counts": jcounts,
                "verified": True,
            })
    return kept


# --------------------------------------------------------- POS (29)
DRAFT_PROMPT = """You write evaluation questions for a machine-learning textbook QA benchmark.
Given ONE passage below, output ONLY a JSON object, no prose, of the form:
{"question": "...", "category": "direct_retrieval" or "retrieval_discrimination",
 "required_facts": ["..."], "anchors": ["..."]}

Rules:
- The question must be self-contained, in-domain (ML/AI statistics), and fully
  answerable from the passage alone, WITHOUT seeing any figure, table or code listing.
- NEVER reference chapters, sections, subsections, exercises, figures, tables,
  equations-by-number, plots, code listings, reviewers, or the book itself.
  No "according to the passage", no page numbers, no ISBN or front-matter trivia.
- required_facts: 1-2 short statements any correct answer must contain.
- anchors: 1-2 VERBATIM quotations copied exactly from the passage (40+ chars each,
  no ellipsis, no paraphrasing) that support the required facts.

PASSAGE:
%s
"""

META_RE = re.compile(
    r"according to the passage|passage say|the passage|this passage|isbn|"
    r"on which page|which page|page number|the book|the chapter|this chapter|"
    r"this text|table of contents|according to the (?:book|chapter|figure|table|"
    r"text|results|scores|cross)|"
    r"\b(?:chapter|section|subsection|exercise|figure|table|equation|listing|"
    r"plot|appendix)s?\s*\d|"
    r"\breviewers?\b|\beditors?\b|\backnowledg|\bpreface\b|"
    r"\b(?:right-hand|left-hand|accompanying|above|below)\s+(?:plot|figure|diagram|"
    r"table|listing)|"
    r"\bApproach\s+\d|\bStep\s+\d\b|\bPart\s+(?:I|II|III|IV|V)\b", re.I)


def draft_question(client, chunk_text: str) -> dict | None:
    prompt = DRAFT_PROMPT % chunk_text
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=1200, reasoning_effort="low",
            )
            raw = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                continue
            obj = json.loads(m.group(0))
            if not (obj.get("question") and obj.get("anchors")):
                continue
            if META_RE.search(str(obj["question"])) or META_RE.search(str(obj.get("category", ""))):
                prompt = (DRAFT_PROMPT % chunk_text) + \
                    "\nREJECTED last attempt: the question mentioned the passage/book/pages. " \
                    "Ask a standalone content question. COPY anchors character-for-character."
                continue
            return obj
        except Exception as exc:  # noqa: BLE001
            print(f"    draft error: {exc}")
            time.sleep(2)
    return None


def verbatim_span(chunk_text: str, quote: str) -> str | None:
    """Return the exact chunk substring matching the quote (whitespace-flexible),
    or None. The returned span is copied FROM the chunk, so downstream
    `anchor_text in chunk` checks pass byte-exact."""
    pat = r"\s+".join(re.escape(t) for t in quote.split())
    mm = re.search(pat, chunk_text)
    if not mm:
        return None
    span = mm.group(0)
    return span if fold(span) == fold(quote) else None


def build_positives(client, n_target=29) -> list:
    from graph import all_chunks, vector_store
    from retrieval import get_doc_hash

    man = json.loads((D / "fact_manifest.json").read_text(encoding="utf-8"))
    ds = json.loads((D / "books_v2.json").read_text(encoding="utf-8-sig"))
    exclude = set()
    for q in ds["questions"]:
        exclude.update(q.get("gold_chunk_ids") or [])
    for case in man["cases"]:
        for fact in case["required_facts"]:
            for a in fact.get("gold_anchors") or []:
                if a.get("chunk_id"):
                    exclude.add(a["chunk_id"])

    id_by_pos = {int(p): did for p, did in vector_store.index_to_docstore_id.items()}
    pool = []
    for i, d in enumerate(all_chunks):
        cid = id_by_pos.get(i)
        if not cid or cid in exclude:
            continue
        text = d.page_content
        if not (400 <= len(text) <= 2200):
            continue
        if "ISBN" in text or "Table of Contents" in text:
            continue
        if re.search(r"section: \*\*(?:Colophon|Index|Cover|Title Page|Copyright|"
                     r"Acknowledgments|Preface|Foreword|Dedication|Contents|"
                     r"Exercises|References|Bibliography|Further Reading)\*\*", text):
            continue
        if re.search(r"\.{5,}", text):
            continue
        if sum(c.isdigit() for c in text) / len(text) > 0.22:
            continue
        book = (d.metadata.get("source") or "").replace("books\\", "").replace(".pdf", "")
        if book not in ("book1", "book2", "book3"):
            continue
        pool.append((i, cid, book, d.metadata.get("page"), text))
    print(f"  eligible chunks (disjoint, length-filtered): {len(pool)}")

    rng = random.Random(17)
    buckets: dict = {}
    for rec in pool:
        b = (rec[2], int(rec[3] or 0) // 10)
        buckets.setdefault(b, []).append(rec)
    keys = sorted(buckets)
    rng.shuffle(keys)
    target_per_book = {"book1": 10, "book2": 10, "book3": 9}
    taken_by_book = {"book1": 0, "book2": 0, "book3": 0}
    kept = []
    for b in keys:
        if len(kept) >= n_target:
            break
        book = b[0]
        if taken_by_book[book] >= target_per_book.get(book, 0):
            continue
        rec = buckets[b][rng.randrange(len(buckets[b]))]
        i, cid, source, page, text = rec
        obj = draft_question(client, text)
        time.sleep(1.8)
        if not obj:
            continue
        anchors = []
        for q in obj.get("anchors") or []:
            span = verbatim_span(text, str(q))
            if span and len(span) >= 40:
                anchors.append(span)
        if not anchors:
            print(f"    {cid[:8]} dropped: no verbatim anchor")
            continue
        facts = [str(f) for f in (obj.get("required_facts") or [])][:2] or ["supported by the anchor"]
        kept.append({
            "case_id": f"p{len(kept)+1:03d}",
            "question": str(obj["question"]),
            "answerability": "answerable",
            "category": obj.get("category") or "direct_retrieval",
            "source_book": source,
            "page": page,
            "chunk_id": cid,
            "chunk_position": i,
            "required_facts": facts,
            "gold_anchors": [{"anchor_text": s, "chunk_id": cid, "role": "positive"} for s in anchors],
            "chunk_text": text,
        })
        taken_by_book[book] += 1
        print(f"    {kept[-1]['case_id']} {source} p{page} anchors={len(anchors)}  {obj['question'][:58]}")
    for k in kept:
        for a in k["gold_anchors"]:
            assert a["anchor_text"] in k["chunk_text"], f"{k['case_id']} anchor not byte-exact"
    return kept


def attach_gap_anchors(gaps: list) -> None:
    """Record the top retrieved chunk per gap topic as the adjacency anchor (the
    retrieval bait the gate will see). Requires the graph to be importable."""
    from graph import hybrid_retriever

    for g in gaps:
        try:
            docs = hybrid_retriever.hybrid_search(g["question"], k=1)
        except Exception as exc:  # noqa: BLE001
            print(f"    {g['case_id']} adjacency anchor failed: {exc}")
            continue
        if docs:
            d = docs[0]
            g["adjacency_anchor"] = {
                "snippet": d.page_content[:400],
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
            }


def write_sheet(out: dict) -> None:
    lines = ["# Held-out candidate set (bootstrap 2026-10-17)", "",
             "Review sitting: confirm/repair each candidate, then freeze k=12 contexts,",
             "context_sha256, and FULL/PARTIAL/UNSUPPORTED labels.", ""]
    lines += [f"## Negatives - mutation swaps ({len(out['negatives_swap'])})", ""]
    for n in out["negatives_swap"]:
        lines += [f"- **{n['case_id']}** [{n['mutation']}] {n['what']}  ",
                  f"  claim: {n['judged_claim'][:170]}  ",
                  f"  evidence: {n['expected_evidence'][:120]}  ",
                  f"  source: {n['source_book']} p{n['source_page']} (`{n['derived_from']}`)", ""]
    lines += [f"## Negatives - corpus gaps ({len(out['negatives_gap'])})", ""]
    for n in out["negatives_gap"]:
        lines += [f"- **{n['case_id']}** {n['question']}  ",
                  f"  absent: {', '.join(n['absent_term_counts'])}", ""]
    lines += [f"## Positives ({len(out['positives'])})", ""]
    for p in out["positives"]:
        lines += [f"- **{p['case_id']}** ({p['source_book']} p{p['page']}, `{p['chunk_id']}`)",
                  f"  Q: {p['question']}",
                  f"  facts: {'; '.join(p['required_facts'])}",
                  f"  anchors: {[a['anchor_text'][:90] for a in p['gold_anchors']]}", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {OUT_MD}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-only", action="store_true")
    args = ap.parse_args()

    print("=" * 96)
    print("HELD-OUT BOOTSTRAP")
    print("=" * 96)

    consumed = json.loads((R / "mutation_negatives_2026-10-12.json").read_text(encoding="utf-8"))
    consumed_claims = [n["judged_claim"] for n in consumed["negatives"]]
    print(f"  consumed dev mutants (dedup set): {len(consumed_claims)}")

    print("\n-- NEG-SWAP --")
    swaps = build_swaps(consumed_claims)
    print("\n-- NEG-GAP --")
    gaps = build_gaps()

    positives = []
    if not args.neg_only:
        print("\n-- POS --")
        from openai import OpenAI
        client = OpenAI(base_url="https://integrate.api.nvidia.com/v1",
                        api_key=os.environ["NVIDIA_API_KEY"],
                        timeout=30.0, max_retries=0)
        print("\n-- GAP adjacency anchors --")
        attach_gap_anchors(gaps)
        positives = build_positives(client)

    out = {
        "created": "2026-10-17",
        "method": "bootstrap_heldout.py: typed swaps of verified anchors + authored "
                  "corpus-gap topics (absent terms 0 hits in all books) + NIM-drafted "
                  "answerables on disjoint stratified chunks with verbatim anchors",
        "negatives_swap": swaps,
        "negatives_gap": gaps,
        "positives": positives,
        "counts": {"negatives_swap": len(swaps), "negatives_gap": len(gaps),
                   "negatives_total": len(swaps) + len(gaps), "positives": len(positives)},
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  wrote {OUT_JSON}")
    write_sheet(out)
    print(f"\n  SUMMARY {out['counts']}")


if __name__ == "__main__":
    main()
