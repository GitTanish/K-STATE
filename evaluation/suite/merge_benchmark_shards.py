"""Merge --only shards of the gated benchmark into one comparable artifact."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

from final_answer_gated_benchmark import summarize  # noqa: E402


def main() -> int:
    shard_paths = [Path(arg).resolve() for arg in sys.argv[1:-1]]
    output = Path(sys.argv[-1]).resolve()
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in shard_paths]

    reference = shards[0]["meta"]
    for shard in shards[1:]:
        for key in ("model", "arms", "top_k", "per_fact_k", "gate_capture", "gate_capture_sha256", "web_enabled", "stage_cache"):
            if shard["meta"].get(key) != reference.get(key):
                raise SystemExit(f"shard metadata mismatch on {key}: {shard['meta'].get(key)!r} vs {reference.get(key)!r}")

    seen: set[str] = set()
    cases: list[dict[str, Any]] = []
    for shard in shards:
        for case in shard["cases"]:
            if case["case_id"] in seen:
                raise SystemExit(f"duplicate case across shards: {case['case_id']}")
            seen.add(case["case_id"])
            cases.append(case)
    cases.sort(key=lambda case: case["case_id"])

    merged_meta = dict(reference)
    merged_meta["n_cases"] = len(cases)
    merged_meta["shard_files"] = [str(path.relative_to(ROOT)).replace("\\", "/") for path in shard_paths]
    merged_meta["shard_count"] = len(shards)
    result = {"meta": merged_meta, "cases": cases}
    result["summary"] = summarize(result)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))
    print("Wrote", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
