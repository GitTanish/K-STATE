"""Generate answers for two context arms (rank truncation vs term-overlap) on an OSS model.

Same production `enumerate` prompt, same pool (k=20), same char budget; only the
selection differs. Evaluation-only: nothing here touches production.

Run: .venv/Scripts/python.exe evaluation/suite/pilot_extractive_generation.py --provider nim --n 3
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
load_dotenv()

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
POOL, BUDGET, MAX_CALLS = 20, 12000, 200
STOP = frozenset("the and for with are was were from that this what how why which does into about between their its can you your use used using".split())
PROVIDERS = {
    "nim": ("https://integrate.api.nvidia.com/v1", ["NVIDIA_API_KEY"]),
    "groq": ("https://api.groq.com/openai/v1", ["GROQ_API_KEY", "GROQ_API_KEY2", "GROQ_API_KEY3", "GROQ_API_KEY5"]),
}
calls = 0


def terms(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 2 and w not in STOP}


def pick_rank(docs, budget):
    out, used = [], 0
    for i, d in enumerate(docs):
        if used + len(d.page_content) > budget:
            break
        out.append(i)
        used += len(d.page_content)
    return out


def pick_overlap(docs, q, budget):
    qt = terms(q)
    order = sorted(range(len(docs)), key=lambda i: (-len(qt & terms(docs[i].page_content)), i))
    out, used = [], 0
    for i in order:
        if used + len(docs[i].page_content) <= budget:
            out.append(i)
            used += len(docs[i].page_content)
    return sorted(out)


def generate(provider, model, messages, max_tokens, key_i):
    global calls
    base, keys = PROVIDERS[provider]
    for attempt in range(6):
        if calls >= MAX_CALLS:
            raise RuntimeError("call cap reached")
        calls += 1
        key = os.environ[keys[(key_i + attempt) % len(keys)]]
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"
        if "nemotron" in model:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t = time.time()
        r = httpx.post(base + "/chat/completions", headers={"Authorization": "Bearer " + key}, json=body, timeout=180)
        if r.status_code == 200:
            j = r.json()
            ch = j["choices"][0]
            u = j.get("usage", {})
            return {
                "answer": (ch["message"].get("content") or "").strip(),
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "latency_s": round(time.time() - t, 2),
            }
        wait = float(r.headers.get("retry-after", 0) or 0) or 5 * (attempt + 1)
        print(f"    HTTP {r.status_code} ({r.text[:80]!r}); sleeping {wait:.0f}s")
        time.sleep(min(wait, 70))
    raise RuntimeError("exhausted retries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(PROVIDERS), required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--pace", type=float, default=0.0, help="seconds between calls")
    a = ap.parse_args()
    model = a.model or {"nim": "nvidia/nemotron-3-super-120b-a12b", "groq": "openai/gpt-oss-120b"}[a.provider]

    from graph import hybrid_retriever, ANSWER_PROMPTS
    prompt = ANSWER_PROMPTS["enumerate"]

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    items = [q for q in data["questions"] if q["category"] != "unanswerable"][: a.n]
    rows = []
    for n, it in enumerate(items):
        docs = hybrid_retriever.hybrid_search(it["question"], k=POOL)[:POOL]
        arms = {"rank": pick_rank(docs, BUDGET), "overlap": pick_overlap(docs, it["question"], BUDGET)}
        row = {"case_id": it["id"], "question": it["question"], "arms": {}}
        for arm, idx in arms.items():
            ctx = "\n\n".join(docs[i].page_content for i in idx)
            msgs = [{"role": "system" if m.type == "system" else "user", "content": m.content}
                    for m in prompt.format_messages(question=it["question"], refined_context=ctx)]
            res = generate(a.provider, model, msgs, a.max_tokens, n)
            res.update(context_chars=len(ctx), n_chunks=len(idx), kept_idx=idx)
            row["arms"][arm] = res
            print(f"{it['id']} {arm:8} chunks={len(idx):2} ctx={len(ctx):5} finish={res['finish_reason']} "
                  f"comp={res['completion_tokens']} {res['latency_s']}s ans_chars={len(res['answer'])}")
            if a.pace:
                time.sleep(a.pace)
        rows.append(row)

    tag = f"{a.provider}_{model.split('/')[-1]}_n{a.n}"
    out = ROOT / "evaluation" / "results" / f"pilot_extractive_{tag}.json"
    out.write_text(json.dumps({"model": model, "budget": BUDGET, "pool": POOL, "calls": calls, "rows": rows}, indent=1), encoding="utf-8")
    print(f"calls={calls}  wrote {out}")


if __name__ == "__main__":
    main()
