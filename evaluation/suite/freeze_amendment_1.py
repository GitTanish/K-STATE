import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
p = ROOT / "evaluation/datasets/citation_probe_prereg_2026-10-12.json"
pre = json.loads(p.read_text(encoding="utf-8"))
assert pre["prereg_sha256"].startswith("7d6e3d45"), "unexpected base sha"

pre["amendment_1"] = {
    "what": "citation-check normalisation",
    "trigger": "Smoke generation on g009 produced a faithful quote that no byte "
               "comparison could match: the PDF extraction dropped a hyphen at a line "
               "break ('samplingimportance-resampling') while the generator restored it "
               "and langchain rendered it as U+2011 ('sampling-importance-resampling').",
    "rule": "NFKC, then drop every hyphen-family codepoint (U+2010..U+2015, U+2212, "
            "U+00AD, U+FE63, U+FF0D and ASCII '-'), then collapse whitespace, then "
            "lowercase.",
    "why_safe": "On the 137-anchor universe the folded comparator matches exactly the "
                "same 87 anchors as the byte comparator: 0 gained, 0 lost. The mismatch "
                "only appears when a DIFFERENT renderer is in the loop, which is the "
                "generator - i.e. exactly the case the check must handle.",
    "guards": {
        "rejects_altered_claim": True,
        "rejects_one_content_word_changed": True,
        "accepts_U+2011_U+002D_and_no_hyphen_renderings": True,
        "known_caveat": "a truncated quote still matches, because containment is the "
                        "predicate. 'Fabricated' therefore means 'content absent from "
                        "state', not 'quote inaccurate or incomplete'."},
}
pre["prereg_sha256_base"] = pre.pop("prereg_sha256")
blob = json.dumps(pre, ensure_ascii=False, sort_keys=True)
pre["prereg_sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
p.write_text(json.dumps(pre, ensure_ascii=False, indent=1), encoding="utf-8")
print("amendment applied; new prereg sha256:", pre["prereg_sha256"])
