"""Convert the pilot generation output into atomic_fact_judge artifact shape.

Context is rebuilt from `kept_idx` rather than stored, because retrieval here is
deterministic (IndexFlatL2 exact + BM25Okapi + RRF), so re-running hybrid_search
reproduces the same pool.

Run: .venv/Scripts/python.exe evaluation/suite/pilot_extractive_to_artifact.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

POOL = 20


def main() -> None:
    src = ROOT / "evaluation" / "results" / "pilot_extractive_nim_nemotron-3-super-120b-a12b_n44.json"
    pilot = json.loads(src.read_text(encoding="utf-8"))

    from graph import hybrid_retriever

    cases = []
    rebuild_mismatch = 0
    for row in pilot["rows"]:
        docs = hybrid_retriever.hybrid_search(row["question"], k=POOL)[:POOL]
        answers = {}
        for arm, res in row["arms"].items():
            ctx = "\n\n".join(docs[i].page_content for i in res["kept_idx"])
            if len(ctx) != res["context_chars"]:
                rebuild_mismatch += 1
            answers[arm] = {
                "answer": res["answer"],
                "context": ctx,
                "candidate_ids": list(range(len(res["kept_idx"]))),
                "question": row["question"],
                "refused": False,
                "gate_blocked": False,
                "finish_reason": res["finish_reason"],
                "completion_tokens": res["completion_tokens"],
            }
        cases.append({"case_id": row["case_id"], "question": row["question"], "answers": answers})

    artifact = {
        "meta": {
            "arms": ["rank", "overlap"],
            "generation_model": pilot["model"],
            "pool": pilot["pool"],
            "budget": pilot["budget"],
            "judge_input": "pilot_extractive (rank truncation vs term-overlap selection)",
        },
        "cases": cases,
    }
    out = ROOT / "evaluation" / "results" / "pilot_extractive_n44_judge_input.json"
    out.write_text(json.dumps(artifact, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"cases={len(cases)} arms={artifact['meta']['arms']} rebuild_mismatch={rebuild_mismatch}")
    print("wrote", out)


if __name__ == "__main__":
    main()
