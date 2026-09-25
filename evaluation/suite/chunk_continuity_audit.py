"""Audit promoted fact anchors for chunk-boundary split risk."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
CHUNKS = ROOT / "chunks.pkl"
OUTPUT = ROOT / "evaluation" / "results" / "chunk_continuity_audit_2026-09-23.json"
K_TOKENS = 64
MIN_K_TOKENS = 16
SPLIT_EDGE_TOKENS = 8


def normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def source_of(doc: Any) -> str:
    return Path(str(doc.metadata.get("source", ""))).stem


def locate(chunk_tokens: list[str], anchor_tokens: list[str]) -> tuple[int | None, int | None]:
    if not anchor_tokens:
        return None, None
    for size in range(len(anchor_tokens), 2, -1):
        needle = anchor_tokens[:size]
        limit = len(chunk_tokens) - size + 1
        for start in range(limit):
            if chunk_tokens[start:start + size] == needle:
                return start, start + size
    return None, None


def main() -> None:
    import pickle

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    chunks = pickle.loads(CHUNKS.read_bytes())
    chunk_tokens = [normalize_tokens(doc.page_content) for doc in chunks]
    chunk_sources = [source_of(doc) for doc in chunks]

    anchors: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        for fact in case["required_facts"]:
            for anchor in fact["gold_anchors"]:
                position = anchor["chunk_position"]
                tokens = chunk_tokens[position]
                anchor_tokens = normalize_tokens(anchor["anchor_text"])
                start, end = locate(tokens, anchor_tokens)
                found = start is not None
                if found:
                    end = start + len(anchor_tokens)
                    distance = min(start, len(tokens) - end)
                    adaptive_k = max(MIN_K_TOKENS, min(K_TOKENS, len(tokens) // 4))
                else:
                    distance = None
                    adaptive_k = None

                split_before = False
                split_after = False
                head = anchor_tokens[:SPLIT_EDGE_TOKENS]
                tail = anchor_tokens[-SPLIT_EDGE_TOKENS:]
                if found and start is not None and start <= adaptive_k and position > 0:
                    previous = chunk_tokens[position - 1]
                    if chunk_sources[position - 1] == chunk_sources[position] and len(previous) >= len(head):
                        split_before = previous[-len(head):] == head
                if found and end is not None and len(tokens) - end <= adaptive_k and position + 1 < len(chunks):
                    following = chunk_tokens[position + 1]
                    if chunk_sources[position + 1] == chunk_sources[position] and len(following) >= len(tail):
                        split_after = following[:len(tail)] == tail

                anchors.append({
                    "case_id": case["case_id"],
                    "fact_id": fact["fact_id"],
                    "fact_role": anchor["role"],
                    "chunk_position": position,
                    "source": anchor["source"],
                    "page": anchor["page"],
                    "anchor_text_tokens": len(anchor_tokens),
                    "anchor_found": found,
                    "token_start": start,
                    "token_end": end,
                    "chunk_token_count": len(tokens),
                    "distance_to_boundary_tokens": distance,
                    "adaptive_k_tokens": adaptive_k,
                    "near_boundary": bool(found and distance is not None and distance <= (adaptive_k or K_TOKENS)),
                    "split_risk": bool(split_before or split_after),
                    "split_before": split_before,
                    "split_after": split_after,
                })

    missing = [row for row in anchors if not row["anchor_found"]]
    flagged = [row for row in anchors if row["near_boundary"]]
    split = [row for row in anchors if row["split_risk"]]
    distances = [row["distance_to_boundary_tokens"] for row in anchors if row["distance_to_boundary_tokens"] is not None]
    result = {
        "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "k_tokens": K_TOKENS,
        "min_k_tokens": MIN_K_TOKENS,
        "split_edge_tokens": SPLIT_EDGE_TOKENS,
        "promoted_anchor_count": len(anchors),
        "chunk_token_count_median": sorted(len(tokens) for tokens in chunk_tokens)[len(chunk_tokens) // 2],
        "missing_anchor_text_count": len(missing),
        "near_boundary_count": len(flagged),
        "split_risk_count": len(split),
        "distance_to_boundary_median_tokens": sorted(distances)[len(distances) // 2] if distances else None,
        "missing": missing,
        "near_boundary": flagged,
        "split_risk": split,
        "anchors": anchors,
    }
    result["passed"] = not missing and not split
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "passed": result["passed"],
        "promoted_anchor_count": result["promoted_anchor_count"],
        "chunk_token_count_median": result["chunk_token_count_median"],
        "missing_anchor_text_count": result["missing_anchor_text_count"],
        "near_boundary_count": result["near_boundary_count"],
        "split_risk_count": result["split_risk_count"],
        "distance_to_boundary_median_tokens": result["distance_to_boundary_median_tokens"],
    }, indent=1))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
