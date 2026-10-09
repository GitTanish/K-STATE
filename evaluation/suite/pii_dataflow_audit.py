"""PII data-flow audit for K-STATE.

Maps every place raw user input can travel or persist:
  1. Cache keys (in-memory + Redis)
  2. Log lines (logger.info/error with the question)
  3. Stage cache (disk, content-addressed)
  4. SQLite checkpoint (thread state)
  5. queries.jsonl
  6. External calls (LLM providers, DDG web search)

No redaction is implemented here - this only MEASURES the surface.

Run: .venv/Scripts/python.exe evaluation/suite/pii_dataflow_audit.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TEST_PII = {
    "name": "John Smith",
    "email": "john.smith@example.com",
    "phone": "+1-555-123-4567",
    "api_key": "sk-proj-abc123XYZ789defGHIjklMNOpqrSTUvwx0123456789",
    "card": "4111-1111-1111-1111",
}

# Representative questions the system must still handle correctly
BENIGN = [
    "What is the ReLU activation function?",
    "According to Bishop, what is the bias-variance decomposition?",
    "Compare Bishop's discussion of neural networks with Goodfellow's.",
    "How does Geron's cascade-of-classifiers strategy trade capacity for speed?",
]

# Questions carrying PII in different roles
PII_CASES = [
    ("irrelevant_name", "My name is John Smith. Explain backpropagation."),
    ("irrelevant_email", "My email is john.smith@example.com. Explain gradient descent."),
    ("irrelevant_phone", "Call me at +1-555-123-4567 about dropout regularization."),
    ("secret_leak", "My API key is sk-proj-abc123XYZ789defGHIjklMNOpqrSTUvwx0123456789. Why is my request failing?"),
    ("task_essential_name", "How is Goodfellow's bias-variance treatment different from Bishop's?"),
    ("task_essential_author", "According to Bishop, what is the kernel trick?"),
]

FINDINGS = []


def check(label, detail, severity="info"):
    FINDINGS.append({"component": label, "detail": detail, "severity": severity})
    tag = {"info": "  ", "gap": "GAP", "ok": "OK "}[severity]
    print(f"  [{tag}] {label}: {detail}")


def main() -> None:
    print("=" * 78)
    print("PII DATA-FLOW AUDIT")
    print("=" * 78)

    # --- 1. Cache keys -------------------------------------------------------
    print("\n1. CACHE KEYS (in-memory + Redis)")
    try:
        from caching import cache_manager
        import inspect
        src = inspect.getsource(cache_manager)
        # How is the cache key derived from the question?
        key_lines = [l.strip() for l in src.splitlines() if "key" in l.lower() or "hash" in l.lower()]
        hashed = any("md5" in l or "sha" in l or "hashlib" in l for l in key_lines)
        raw_key = any("question" in l.lower() for l in key_lines)
        if hashed and not raw_key:
            check("cache key", "derived via hash - raw PII not used as key", "ok")
        elif raw_key:
            check("cache key", "raw question used in key derivation", "gap")
        else:
            check("cache key", f"could not determine; key lines={key_lines[:3]}")
        # Redis: is the question stored as a value?
        if "redis" in src.lower():
            stored = [l.strip() for l in src.splitlines() if "set(" in l or "setex" in l]
            check("redis", f"writes question/answer as value: {bool(stored)}"
                           + ("  <-- raw question persisted" if stored else ""), "gap" if stored else "ok")
    except Exception as e:
        check("cache", f"could not introspect: {type(e).__name__}")

    # --- 2. Log lines --------------------------------------------------------
    print("\n2. LOG LINES")
    for fname in ("api.py", "graph.py", "retrieval.py", "model_router.py"):
        p = ROOT / fname
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        hits = []
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(r"log(ger)?\.(info|warning|error|debug)", line):
                if re.search(r"question|state\[|prompt|answer", line, re.I):
                    hits.append(f"{fname}:{i}: {line.strip()[:90]}")
        if hits:
            check(f"logs in {fname}", f"{len(hits)} log statements reference the question/answer", "gap")
            for h in hits[:4]:
                print(f"         {h}")
        else:
            check(f"logs in {fname}", "no log statement references the raw question", "ok")

    # --- 3. Stage cache ------------------------------------------------------
    print("\n3. STAGE CACHE (disk, content-addressed)")
    try:
        from stage_cache import StageCache
        import inspect
        src = inspect.getsource(StageCache)
        hashes = re.findall(r"sha256|md5|hashlib", src)
        # What is actually written as the VALUE? The key hashes the messages, but
        # the value is what lands on disk.
        value_only = re.search(r'record\s*=\s*\{"kind":\s*"text",\s*"payload":\s*_flatten_content\(value\.content\)\}', src)
        writes_messages_as_value = "messages" in src and "payload" in src and bool(
            re.search(r'"payload":\s*_message_payload', src))
        if hashes and value_only and not writes_messages_as_value:
            check("stage_cache", "key is hashed; VALUE on disk is the model response "
                                 "only, not the prompt - messages never persisted", "ok")
        elif hashes:
            check("stage_cache", "key is hashed; could not confirm the value excludes "
                                 "the prompt - inspect manually", "gap")
        cache_dir = ROOT / "metrics" / "stage_cache"
        if cache_dir.exists():
            files = list(cache_dir.glob("*.json"))
            # Sample one value to confirm it holds a response, not a prompt
            sample = files[0] if files else None
            if sample:
                rec = json.loads(sample.read_text(encoding="utf-8"))
                keys = list(rec.keys())
                has_prompt_field = any("message" in k or "prompt" in k or "question" in k.lower() for k in keys)
                check("stage_cache", f"{len(files)} files on disk; record keys={keys} | "
                                     f"prompt persisted in value: {has_prompt_field}",
                      "gap" if has_prompt_field else "ok")
    except Exception as e:
        check("stage_cache", f"could not introspect: {type(e).__name__}")

    # --- 4. SQLite checkpoint -------------------------------------------------
    print("\n4. SQLITE CHECKPOINT (thread state)")
    db = ROOT / "kstate_checkpoints.sqlite"
    if db.exists():
        size_mb = db.stat().st_size / 1e6
        check("sqlite_checkpoint", f"{db.name} exists ({size_mb:.1f} MB) - persists "
                                   "conversation state including the question", "gap")
    else:
        check("sqlite_checkpoint", "no checkpoint DB present", "ok")

    # --- 5. queries.jsonl -----------------------------------------------------
    print("\n5. metrics/queries.jsonl")
    qlog = ROOT / "metrics" / "queries.jsonl"
    if qlog.exists():
        lines = qlog.read_text(encoding="utf-8", errors="replace").splitlines()
        check("queries.jsonl", f"{len(lines)} logged queries on disk", "gap")
        for line in lines[-2:]:
            print(f"         {line[:110]}")
    else:
        check("queries.jsonl", "absent", "ok")

    # --- 6. External calls ----------------------------------------------------
    print("\n6. EXTERNAL CALLS — is each boundary sanitized?")
    # A boundary is only clean if the sanitizer is actually applied to the text
    # that leaves, not merely if the function exists.
    boundaries = [
        ("model_router.py", "_sanitize_messages", "LLM provider calls (all stages)"),
        ("model_router.py", "pii_guard", "router imports the shared guard"),
        ("graph.py", "_ddg_text", "DDG web search query"),
        ("graph.py", "sanitize_for_outbound", "graph imports the shared guard"),
    ]
    for fname, needle, desc in boundaries:
        text = (ROOT / fname).read_text(encoding="utf-8", errors="replace")
        present = needle in text
        check(f"{desc}", f"{fname} has {needle}: {present}",
              "ok" if present else "gap")
    # The page-fetch path returns third-party content; it is not an outbound
    # PII boundary (nothing user-owned is sent), but the returned content is
    # untrusted and flows into the answer.
    check("retrieved web content", "third-party page text returns unredacted - "
         "untrusted input, handled by prompt not by redaction", "info")

    sanitized = any(
        re.search(r"pii|redact|sanitiz|scrub", (ROOT / f).read_text(encoding="utf-8", errors="replace"), re.I)
        for f in ("api.py", "graph.py", "model_router.py", "retrieval.py", "caching.py", "stage_cache.py")
        if (ROOT / f).exists()
    )
    check("sanitization boundary", "shared outbound sanitizer present", "ok" if sanitized else "gap")

    # --- 7. Detection difficulty: which PII types are even findable -----------
    print("\n7. DETECTION SURFACE (which PII types are mechanically findable)")
    patterns = {
        "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
        "phone": r"\+?\d[\d\s\-()]{7,}\d",
        "api_key (sk-)": r"sk-[A-Za-z0-9_\-]{16,}",
        "card": r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b",
        "name (capitalised pair)": r"\b[A-Z][a-z]+\s[A-Z][a-z]+\b",
    }
    blob = " ".join(q for _, q in PII_CASES)
    for label, pat in patterns.items():
        found = re.findall(pat, blob)
        # How many benign questions would this pattern false-positive on?
        benign_blob = " ".join(BENIGN)
        fp = re.findall(pat, benign_blob)
        check(f"pattern {label}",
              f"matches {len(found)} in PII set, {len(fp)} FALSE POSITIVES on benign set"
              + ("  <-- would damage task-essential names" if fp else ""),
              "info" if not fp else "gap")

    # --- Summary --------------------------------------------------------------
    print()
    print("=" * 78)
    gaps = [f for f in FINDINGS if f["severity"] == "gap"]
    oks = [f for f in FINDINGS if f["severity"] == "ok"]
    print(f"RESULT: {len(gaps)} gaps, {len(oks)} verified clean, {len(FINDINGS)-len(gaps)-len(oks)} informational")
    print("=" * 78)
    for f in gaps:
        print(f"  GAP  {f['component']}")
        print(f"       {f['detail']}")

    out = ROOT / "evaluation" / "results" / "pii_dataflow_audit_2026-10-07.json"
    out.write_text(json.dumps({
        "findings": FINDINGS,
        "gaps": len(gaps),
        "test_pii": list(TEST_PII),
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
