"""Apply the approved g060/g069/g083 adjudications to books_v2."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
PROPOSALS = ROOT / "evaluation" / "datasets" / "books_v2_case_adjudication_2026-09-23.json"
CHUNKS = ROOT / "chunks.pkl"
FAISS_MAPPING = ROOT / "faiss_index" / "index.pkl"
ANCHOR_TEXT = {
    "g060-f01": "averaged over all possible data generating distributions every classification algorithm has the same error rate",
    "g060-f02": "we must design our machine learning algorithms to perform well on a specific task",
    "g060-f03": "decomposition of the expected squared loss",
    "g060-f04": "a high bias model is most likely to underfit the training data",
    "g069-f01": "receives a corrupted data point as input",
    "g069-f02": "trained to predict the original uncorrupted data point",
    "g083-f01": "train the new smaller model to match",
    "g083-f02": "posterior distribution over the incorrect classes",
}


def verify_anchors(anchors: list[dict[str, Any]], chunks: list[Any], mapping: dict[int, str]) -> None:
    for anchor in anchors:
        position = anchor["chunk_position"]
        if position < 0 or position >= len(chunks):
            raise ValueError(f"anchor position out of range: {position}")
        doc = chunks[position]
        source = Path(str(doc.metadata.get("source", ""))).stem
        if source != anchor["source"]:
            raise ValueError(f"source mismatch at {position}: {source} != {anchor['source']}")
        if mapping.get(position) != anchor["chunk_id"]:
            raise ValueError(f"chunk UUID mismatch at {position}")
        digest = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
        if anchor.get("content_sha256") and digest != anchor["content_sha256"]:
            raise ValueError(f"content hash mismatch at {position}")


def apply_fact_anchors(question: dict[str, Any], decision: dict[str, Any], chunks: list[Any], mapping: dict[int, str]) -> None:
    facts = decision["proposed_facts"]
    all_anchors = []
    fact_anchors = []
    for fact in facts:
        anchors = fact["anchors"]
        verify_anchors(anchors, chunks, mapping)
        anchored = []
        for anchor in anchors:
            item = dict(anchor)
            item["anchor_text"] = ANCHOR_TEXT[fact["fact_id"]]
            anchored.append(item)
        all_anchors.extend(anchored)
        fact_anchors.append({"fact_id": fact["fact_id"], "anchors": anchored})
    unique = {}
    for anchor in all_anchors:
        unique[anchor["chunk_position"]] = anchor
    question["required_facts"] = [fact["statement"] for fact in facts]
    question["required_sources"] = decision["proposed_required_sources"]
    question["source_status"] = "adjudicated"
    question["fact_anchors"] = fact_anchors
    question["gold_chunk_ids"] = [unique[pos]["chunk_id"] for pos in sorted(unique)]
    question["gold_chunk_pos"] = sorted(unique)
    question["gold_chunk_status"] = "matched"
    question["gold_chunk_reason"] = "adjudicated fact-level anchors"


def apply_decisions(
    data: dict[str, Any],
    decisions: list[dict[str, Any]],
    chunks: list[Any],
    mapping: dict[int, str],
) -> list[str]:
    by_id = {q["id"]: q for q in data["questions"]}
    applied: list[str] = []
    for decision in decisions:
        qid = decision["case_id"]
        question = by_id[qid]
        if "set" in decision:
            # Declarative overlay (2026-10-12). The hand-applied corrections - R3's
            # g055/g077 rewrites, the g059 Option A adjudication, the g065-f03 reword -
            # were previously applied by bespoke scripts that the replay could not
            # reproduce, so verify_dataset_pipeline.py reported them as unexplained
            # drift. They are now recorded as data and applied here.
            for key, value in decision["set"].items():
                question[key] = value
            question["adjudication_note"] = decision["decision"]
            applied.append(qid)
            continue
        apply_fact_anchors(question, decision, chunks, mapping)
        if qid == "g069":
            question["reference_answer"] = "The DAE draws a corrupted input x-tilde from C(x~|x) and trains to predict the original uncorrupted x."
        if qid == "g083":
            question["category"] = "direct_retrieval"
            question["answerability"] = "answerable"
            question["expected_verdict"] = "CORRECT"
            question["accept_verdicts"] = ["CORRECT"]
            question["expected_insufficient_behavior"] = "not applicable after answerability adjudication"
            question["expected_evidence"] = "train the new smaller model to match"
            question["reference_answer"] = "A student model is trained on outputs from a larger teacher model and can copy the teacher's posterior distribution over incorrect classes."
            question["insufficient_supporting_passage"] = ""
        question["adjudication_note"] = decision["decision"]
        applied.append(qid)
    return applied


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DATASET))
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    proposals = json.loads(PROPOSALS.read_text(encoding="utf-8"))
    chunks = pickle.loads(CHUNKS.read_bytes())
    mapping = pickle.loads(FAISS_MAPPING.read_bytes())[1]
    applied = apply_decisions(data, proposals["decisions"], chunks, mapping)
    dataset_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Applied", applied, "to", dataset_path)


if __name__ == "__main__":
    main()
