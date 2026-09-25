"""Mine deterministic candidate chunks for pending fact-level anchors."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
CHUNKS = ROOT / "chunks.pkl"
OUTPUT = ROOT / "evaluation" / "datasets" / "books_v2_fact_anchor_candidates_2026-09-23.json"

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with", "does",
    "what", "which", "how", "why", "into", "than", "then", "their", "there",
    "all", "any", "no", "not", "but", "can", "could", "may", "might", "must",
    "shall", "should", "will", "would", "do", "does", "did", "done", "have",
    "has", "had", "been", "being", "were", "was", "its", "it's", "each",
    "every", "some", "such", "only", "also", "more", "most", "less", "least",
    "very", "much", "many", "same", "other", "another", "these", "those",
    "they", "them", "he", "she", "we", "you", "i", "his", "her", "our",
    "corpus", "book", "books", "printed", "print", "page", "pages", "chapter",
    "absent", "hits", "hit", "cover", "covers", "covered", "mentioned",
    "mention", "exists", "exist", "stated", "states", "state", "give", "gives",
    "given", "value", "values", "number", "exact", "exactness", "probed",
    "related", "asking", "asks", "asked", "resulting", "contains", "contain",
    "geron", "bishop", "goodfellow", "chollet", "author", "authors",
}

MATH_SYMBOLS = {
    ">=": " ge ", "<=": " le ", "!=": " ne ", "==": " eq ", "->": " to ",
    "=>": " implies ", "<-": " from ", "⩾": " ge ", "⩽": " le ", "≥": " ge ",
    "≤": " le ", "≠": " ne ", "≈": " approx ", "∼": " approx ", "~": " approx ",
    "×": " times ", "·": " times ", "±": " plusminus ", "∥": " parallel ",
    "→": " to ", "←": " from ", "∞": " infinity ", "∑": " sum ", "∏": " product ",
    "|": " ", "^": " ", "+": " plus ", "−": " minus ", "–": " ", "—": " ",
    "“": " ", "”": " ", "‘": " ", "’": " ", "′": " ",
}


def normalize_math(text: str) -> str:
    """Expand comparison/operator symbols into words before tokenizing."""
    result = str(text or "").lower()
    for symbol, replacement in MATH_SYMBOLS.items():
        result = result.replace(symbol, replacement)
    return result


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", normalize_math(text)).strip()


def tokens(text: str) -> list[str]:
    """Content tokens. Two-character tokens are kept: symbolic facts such as
    'KL(q||p) >= 0' lose every content word if shorter tokens are dropped."""
    return [token for token in norm(text).split() if len(token) >= 2 and token not in STOP]


def coverage(fact_tokens: set[str], text: str) -> float:
    if not fact_tokens:
        return 0.0
    present = set(tokens(text))
    return len(fact_tokens & present) / len(fact_tokens)


def score_chunk(
    position: int,
    doc: Any,
    fact_tokens: set[str],
    legacy_positions: set[int],
    evidence_pages: set[int],
) -> dict[str, Any] | None:
    source = Path(str(doc.metadata.get("source", ""))).stem
    text = str(doc.page_content)
    ratio = coverage(fact_tokens, text)
    priority = 2 if position in legacy_positions else 1 if doc.metadata.get("page") in evidence_pages else 0
    if ratio < 0.12 and priority == 0:
        return None
    return {
        "chunk_position": position,
        "source": source,
        "page": doc.metadata.get("page"),
        "page_end": doc.metadata.get("page_end"),
        "coverage": round(ratio, 4),
        "priority": priority,
        "matched_tokens": sorted(fact_tokens & set(tokens(text))),
        "excerpt": text[:900],
    }


def main() -> None:
    import pickle

    manifest = json.loads(DATASET.read_text(encoding="utf-8"))
    chunks = pickle.loads(CHUNKS.read_bytes())
    mapping = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())[1]
    rows = []
    for case in manifest["cases"]:
        sources = set(case.get("required_sources") or [])
        if not sources and case["answerability"] == "unanswerable":
            expected = case["required_facts"][0].get("legacy_anchor", {}).get("expected_book")
            sources = {expected} if expected else set()
        for fact in case["required_facts"]:
            if fact["adjudication_status"] == "adjudicated":
                continue
            fact_tokens = set(tokens(fact["statement"]))
            legacy_positions = set(fact.get("legacy_anchor", {}).get("gold_chunk_pos") or [])
            evidence_pages = set(fact.get("legacy_anchor", {}).get("evidence_pages_pdf") or [])
            candidates = []
            for position, doc in enumerate(chunks):
                source = Path(str(doc.metadata.get("source", ""))).stem
                if sources and source not in sources:
                    continue
                scored = score_chunk(position, doc, fact_tokens, legacy_positions, evidence_pages)
                if scored is None:
                    continue
                scored["chunk_id"] = mapping.get(position)
                candidates.append(scored)
            candidates.sort(key=lambda row: (-row["priority"], -row["coverage"], row["chunk_position"]))
            rows.append({
                "case_id": case["case_id"],
                "fact_id": fact["fact_id"],
                "statement": fact["statement"],
                "source_scope": sorted(sources),
                "statement_tokens": sorted(fact_tokens),
                "candidates": candidates[:10],
            })
    output = {
        "version": "books_v2_fact_anchor_candidates",
        "status": "candidates_only_not_gold",
        "source_manifest": str(DATASET.relative_to(ROOT)).replace("\\", "/"),
        "pending_fact_count": len(rows),
        "cases": rows,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT, "pending facts", len(rows))


if __name__ == "__main__":
    main()
