"""One-off: draft demand-encoded questions for the 12 held-out swap negatives.

NIM gpt-oss-20b, reasoning_effort=low, temp=0. Output is a REVIEW artifact:
every question must be approved/edited/rejected in the human sitting, and the
reviewer must check the frozen context cannot answer it (even indirectly).
"""
import json
import os
import re
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv(".env")
from openai import OpenAI  # noqa: E402

cand = json.load(open("evaluation/datasets/heldout_candidates_2026-10-17.json", encoding="utf-8"))
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1",
                api_key=os.environ["NVIDIA_API_KEY"], timeout=30.0, max_retries=0)

META_RE = re.compile(
    r"(?i)\b(section|chapter|figure|table|equation|exercise|passage|the text|the book|"
    r"the corpus|page|appendix|listing|part)\b")

PROMPT = """You draft ONE evaluation question for an answerability benchmark over three machine-learning textbooks (Bishop PRML, Goodfellow Deep Learning, Geron Hands-On ML).
The FROZEN CLAIM below is a mutation of a sentence that exists in the books: one detail was changed, so the claim as written appears NOWHERE in the corpus.
Write a natural, self-contained question that DEMANDS the specific detail carried by the FROZEN CLAIM, in the style of real benchmark questions ("What exact X does Y use/state/achieve?"). Requirements:
- No yes/no questions.
- NEVER reference a section, chapter, figure, table, equation, exercise, appendix, page, passage, book, or the text/corpus. The question must stand alone without them.
- No mention of mutations.
- If the mutated detail were true, a model answering from the books would need exactly that detail.
- Keep it under 30 words.
Return ONLY JSON: {{"question": "..."}}

FROZEN CLAIM: {claim}
MUTATION: {what}
ORIGINAL WORDING NEARBY (for grounding only): {orig}
"""


def norm_span(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


spans: dict = {}
for n in cand["negatives_swap"]:
    spans.setdefault(norm_span(n["expected_evidence"]), []).append(n["case_id"])

out = []
for n in cand["negatives_swap"]:
    q = None
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model="openai/gpt-oss-20b", reasoning_effort="low",
                messages=[{"role": "user", "content": PROMPT.format(
                    claim=n["judged_claim"][:400], what=n["what"],
                    orig=n["expected_evidence"][:300])}],
                temperature=0, max_tokens=300)
            raw = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                obj = json.loads(m.group(0))
                cand_q = (obj.get("question") or "").strip()
                if cand_q and not META_RE.search(cand_q):
                    q = cand_q
                    break
                if cand_q:
                    print(f"  {n['case_id']} lint-reject: {cand_q}")
        except Exception as e:  # noqa: BLE001
            print(n["case_id"], "err", str(e)[:80])
            time.sleep(2)
    print(f"{n['case_id']} [{n['mutation']}] {q}")
    others = [c for c in spans[norm_span(n["expected_evidence"])] if c != n["case_id"]]
    out.append({
        "case_id": n["case_id"], "mutation": n["mutation"], "what": n["what"],
        "question": q, "judged_claim": n["judged_claim"],
        "expected_evidence": n["expected_evidence"],
        "shared_span_with": others,
        "dispatch_note": "reviewer: check the frozen context canNOT answer this, even "
                         "indirectly (the original sentence may contradict the mutated "
                         "detail - if so, reject or reclass). If shared_span_with is "
                         "non-empty, this swap overlaps another case's source sentence; "
                         "keeping both spends two slots on one span.",
    })
    time.sleep(1.2)

if any(o["shared_span_with"] for o in out):
    print("\nspan overlaps:")
    seen = set()
    for o in out:
        key = tuple(sorted([o["case_id"]] + o["shared_span_with"]))
        if o["shared_span_with"] and key not in seen:
            seen.add(key)
            print(" ", ", ".join(key))

payload = {
    "created": datetime.now(timezone.utc).isoformat(),
    "generator": "openai/gpt-oss-20b via NIM, reasoning_effort=low, temp=0",
    "purpose": "demand-encoded questions for the 12 held-out swap negatives; "
               "reviewer must edit/approve",
    "questions": out,
}
os.makedirs("evaluation/review", exist_ok=True)
json.dump(payload, open("evaluation/review/heldout_swap_questions.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print()
print("wrote evaluation/review/heldout_swap_questions.json")
