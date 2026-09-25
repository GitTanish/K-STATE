"""Promote verified citation anchors into books_v2 fact-level ground truth."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
SAVED_PROBE = ROOT / "evaluation" / "results" / "fact_citation_adjudication_2026-09-23.json"
SHUFFLED_PROBE = ROOT / "evaluation" / "results" / "fact_citation_adjudication_shuffled_2026-09-23.json"
CHUNKS = ROOT / "chunks.pkl"
FAISS_MAPPING = ROOT / "faiss_index" / "index.pkl"
OUTPUT_DIR = ROOT / "evaluation" / "results"

RESOLVED_OVERRIDES: dict[str, list[int]] = {
    "g002-f01": [147],
    "g002-f02": [148],
    "g054-f03": [4043],
    "g057-f03": [5535],
    "g062-f01": [807, 5507, 5512, 5518],
    "g062-f02": [804, 806],
    "g062-f03": [5512, 5518, 5519],
    "g066-f01": [2823],
    "g068-f02": [3304],
    "g068-f03": [3304],
    "g074-f01": [2890],
    "g074-f02": [2890],
    "g075-f01": [3974],
    "g010-f02": [2702, 2703],
    "g016-f02": [3604],
    "g049-f02": [3304],
    "g051-f02": [5548],
    "g051-f03": [5548],
    "g058-f03": [5537],
    "g059-f01": [1415, 1484],
    "g059-f02": [1416, 1419],
    "g063-f03": [3602, 3604],
    "g065-f02": [1416, 1419],
    "g065-f03": [1416, 1454],
    "g066-f03": [2823, 2826],
    "g070-f01": [5694, 5697],
    "g073-f02": [1415, 1454],
    "g073-f03": [1415, 1484],
    "g074-f03": [2890, 2827],
}

STATEMENT_OVERRIDES = {
    "g059-f02": "prototype-based clustering by nearest centroid",
}

NEGATIVE_PROBE_ANCHORS: dict[str, list[int]] = {
    "g077-f01": [5934],
    "g077-f02": [5934],
    "g078-f01": [3513],
    "g078-f02": [3513],
    "g079-f01": [3793],
    "g079-f02": [3793],
    "g079-f03": [3793],
    "g080-f01": [5631],
    "g080-f02": [5631],
    "g081-f01": [5387],
    "g081-f02": [5387],
    "g082-f01": [5702],
    "g082-f02": [5702],
}

SOURCE_STATUS_FIXES = {
    "g057": {"required_sources": ["book1", "book3"], "source_status": "adjudicated"},
    "g059": {"required_sources": ["book1"], "source_status": "adjudicated"},
    "g062": {"required_sources": ["book1", "book3"], "source_status": "adjudicated"},
}

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with", "does",
    "what", "which", "how", "why", "into", "than", "then", "their", "there",
}


def normalize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def coverage(statement: str, text: str) -> float:
    wanted = {token for token in normalize(statement) if len(token) >= 3 and token not in STOP}
    if not wanted:
        return 0.0
    present = {token for token in normalize(text) if len(token) >= 3 and token not in STOP}
    return len(wanted & present) / len(wanted)


def select_anchor_text(statement: str, chunk_text: str) -> str:
    tokens = list(re.finditer(r"\S+", chunk_text))
    if not tokens:
        return chunk_text.strip()
    window_tokens = 40
    stride_tokens = 10
    if len(tokens) <= window_tokens:
        return chunk_text.strip()
    best = (-1.0, 0, len(chunk_text))
    for start_index in range(0, len(tokens) - window_tokens + 1, stride_tokens):
        start = tokens[start_index].start()
        end = tokens[start_index + window_tokens - 1].end()
        score = coverage(statement, chunk_text[start:end])
        if score > best[0]:
            best = (score, start, end)
    if best[0] <= 0.0:
        return chunk_text.strip()
    return chunk_text[best[1]:best[2]].strip()


def probe_positions(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    positions: dict[str, dict[str, Any]] = {}
    for case in payload["cases"]:
        for fact in case["facts"]:
            row = dict(fact)
            if "reported_confidence" not in row and "confidence" in row:
                row["reported_confidence"] = row["confidence"]
            positions[fact["fact_id"]] = row
    return positions


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_anchor(position: int, statement: str, role: str, chunks: list[Any], mapping: dict[int, str]) -> dict[str, Any]:
    doc = chunks[position]
    text = str(doc.page_content)
    anchor_text = select_anchor_text(statement, text)
    if anchor_text not in text:
        raise ValueError(f"anchor text is not a literal substring at {position}")
    return {
        "source": Path(str(doc.metadata.get("source", ""))).stem,
        "page": int(doc.metadata.get("page")),
        "chunk_id": mapping[position],
        "chunk_position": position,
        "anchor_text": anchor_text,
        "role": role,
    }


def promote_dataset(
    data: dict[str, Any],
    saved: dict[str, dict[str, Any]],
    shuffled: dict[str, dict[str, Any]],
    chunks: list[Any],
    mapping: dict[int, str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    unresolved: list[str] = []
    low_coverage: list[dict[str, Any]] = []
    counters = {
        "two_order_consensus": 0,
        "deterministic_source_override": 0,
        "source_verified_negative_probe": 0,
        "previously_adjudicated": 0,
    }

    for question in data["questions"]:
        qid = question["id"]
        if qid in SOURCE_STATUS_FIXES:
            question.update(SOURCE_STATUS_FIXES[qid])
        existing = {
            group["fact_id"]: group.get("anchors", [])
            for group in question.get("fact_anchors") or []
        }
        fact_anchors: list[dict[str, Any]] = []
        all_positions: set[int] = set()
        for index, statement in enumerate(question.get("required_facts") or [], 1):
            fact_id = f"{qid}-f{index:02d}"
            if fact_id in STATEMENT_OVERRIDES:
                question["required_facts"][index - 1] = STATEMENT_OVERRIDES[fact_id]
                statement = STATEMENT_OVERRIDES[fact_id]
            if existing.get(fact_id):
                fact_anchors.append({"fact_id": fact_id, "anchors": existing[fact_id]})
                all_positions.update(anchor["chunk_position"] for anchor in existing[fact_id])
                counters["previously_adjudicated"] += 1
                continue
            if question["answerability"] == "unanswerable":
                positions = NEGATIVE_PROBE_ANCHORS[fact_id]
                role = "negative_probe"
                method = "source_verified_negative_probe"
                counters[method] += 1
            else:
                saved_position = saved.get(fact_id, {}).get("selected_chunk_position")
                shuffled_position = shuffled.get(fact_id, {}).get("selected_chunk_position")
                if fact_id in RESOLVED_OVERRIDES:
                    positions = RESOLVED_OVERRIDES[fact_id]
                    method = "deterministic_source_override"
                    counters[method] += 1
                elif saved_position is not None and saved_position == shuffled_position:
                    positions = [saved_position]
                    method = "two_order_consensus"
                    counters[method] += 1
                else:
                    unresolved.append(fact_id)
                    continue
                role = "positive"
            anchors = [
                build_anchor(position, statement, role, chunks, mapping)
                for position in positions
            ]
            if question["answerability"] == "answerable":
                required_sources = set(question.get("required_sources") or [])
                for anchor in anchors:
                    if required_sources and anchor["source"] not in required_sources:
                        raise ValueError(f"{fact_id} anchor source {anchor['source']} outside required sources")
            for anchor in anchors:
                ratio = coverage(statement, anchor["anchor_text"])
                if ratio < 0.34:
                    low_coverage.append({
                        "fact_id": fact_id,
                        "chunk_position": anchor["chunk_position"],
                        "statement_coverage": round(ratio, 3),
                        "statement": statement,
                        "anchor_text": anchor["anchor_text"][:220],
                    })
            fact_anchors.append({"fact_id": fact_id, "anchors": anchors})
            all_positions.update(positions)
            rows.append({
                "fact_id": fact_id,
                "case_id": qid,
                "answerability": question["answerability"],
                "method": method,
                "chunk_positions": positions,
                "saved_position": saved.get(fact_id, {}).get("selected_chunk_position"),
                "shuffled_position": shuffled.get(fact_id, {}).get("selected_chunk_position"),
                "saved_confidence": saved.get(fact_id, {}).get("reported_confidence"),
                "shuffled_confidence": shuffled.get(fact_id, {}).get("reported_confidence"),
            })

        if unresolved:
            raise SystemExit(f"unresolved facts: {unresolved}")
        if not fact_anchors:
            continue
        question["fact_anchors"] = fact_anchors
        if question["answerability"] == "answerable":
            question["gold_chunk_pos"] = sorted(all_positions)
            question["gold_chunk_ids"] = [mapping[position] for position in sorted(all_positions)]
            question["gold_chunk_status"] = "matched"
            question["gold_chunk_reason"] = "fact-level two-order citation adjudication"
        question["adjudication_note"] = "fact_anchor_promotion_2026-09-23"

    return {
        "promoted_fact_count": len(rows),
        "previously_adjudicated_fact_count": counters["previously_adjudicated"],
        "two_order_consensus_fact_count": counters["two_order_consensus"],
        "deterministic_override_fact_count": counters["deterministic_source_override"],
        "negative_probe_fact_count": counters["source_verified_negative_probe"],
        "resolved_override_fact_ids": sorted(RESOLVED_OVERRIDES),
        "statement_overrides": STATEMENT_OVERRIDES,
        "negative_probe_fact_ids": sorted(NEGATIVE_PROBE_ANCHORS),
        "source_status_fixes": SOURCE_STATUS_FIXES,
        "low_statement_coverage_anchor_count": len(low_coverage),
        "low_statement_coverage_anchors": low_coverage,
        "facts": rows,
    }


def main() -> None:
    import argparse
    import pickle

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dataset", default=str(DATASET))
    parser.add_argument("--saved-probe", default=str(SAVED_PROBE))
    parser.add_argument("--shuffled-probe", default=str(SHUFFLED_PROBE))
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = OUTPUT_DIR / f"fact_anchor_promotion_{time.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing artifact {output_path}; pass --overwrite to replace it")

    data = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    chunks = pickle.loads(CHUNKS.read_bytes())
    mapping = pickle.loads(FAISS_MAPPING.read_bytes())[1]
    saved = probe_positions(Path(args.saved_probe))
    shuffled = probe_positions(Path(args.shuffled_probe))

    result = promote_dataset(data, saved, shuffled, chunks, mapping)
    dataset_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    result = {
        "run_id": uuid.uuid4().hex,
        "dataset": str(dataset_path.relative_to(ROOT)).replace("\\", "/"),
        "input_fingerprints": {
            str(Path(args.saved_probe).relative_to(ROOT)).replace("\\", "/"): digest(Path(args.saved_probe)),
            str(Path(args.shuffled_probe).relative_to(ROOT)).replace("\\", "/"): digest(Path(args.shuffled_probe)),
            "chunks.pkl": digest(CHUNKS),
            "faiss_index/index.pkl": digest(FAISS_MAPPING),
        },
        "promotion_rule": (
            "two-order consensus, or a deterministic source-verified override listed in "
            "RESOLVED_OVERRIDES; never a single probe verdict and never probe confidence"
        ),
        **result,
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "promoted_fact_count",
        "previously_adjudicated_fact_count",
        "two_order_consensus_fact_count",
        "deterministic_override_fact_count",
        "negative_probe_fact_count",
        "low_statement_coverage_anchor_count",
    )}, indent=1))
    print("Wrote", dataset_path)
    print("Wrote", output_path)


if __name__ == "__main__":
    main()
