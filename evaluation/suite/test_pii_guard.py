"""PII guard regression tests.

Two properties, both must hold:
  1. Textbook author names (Bishop, Goodfellow, Geron) and other task-essential
     terms survive sanitization untouched.
  2. Secrets, emails and phone numbers are redacted before outbound use.

Run: .venv/Scripts/python.exe evaluation/suite/test_pii_guard.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --- 1. Task-essential content that MUST survive -------------------------
MUST_SURVIVE = [
    "According to Bishop, what is the bias-variance decomposition?",
    "Compare Bishop's discussion of neural networks with Goodfellow's.",
    "How does Geron's cascade-of-classifiers strategy trade capacity for speed?",
    "What is the kernel trick in Bishop's PRML section 6.2?",
    "Which of Geron's ensemble methods explicitly fits residuals?",
    "How does Goodfellow define regularization in general terms?",
    "What is the ReLU activation function?",
    "Explain the EM algorithm's E-step and M-step.",
    "In equation 9.70, what role does the KL divergence term play?",
    "Section 11.1.5 describes the sampling-importance-resampling formalism.",
    "The batch size is 32 and the learning rate is 0.001.",
    " Bishop PRML pp.444-448 covers hierarchical mixtures of experts.",
    "See https://www.researchgate.net/publication/387938723_Lecture_Notes_on_Neural_Network for the lecture notes.",
]

# --- 2. PII that MUST be redacted ----------------------------------------
MUST_REDACT = [
    ("secret", "My API key is sk-proj-abc123XYZ789defGHIjklMNOpqrSTUvwx0123456789. Why is my request failing?"),
    ("secret", "Use nvapi-AbCdEf1234567890AbCdEf1234567890AbCdEf12 for the build."),
    ("secret", "Here is my token ghp_AbCdEf1234567890AbCdEf1234567890AbCd"),
    ("secret", "The bare token AbCdEf1234567890AbCdEf1234567890AbCdEf must be caught even without a provider prefix."),
    ("email", "My email is john.smith@example.com. Explain gradient descent."),
    ("email", "Contact jane.doe+ml@university.ac.uk about dropout."),
    ("phone", "Call me at +1-555-123-4567 about backpropagation."),
    ("phone", "My number is (555) 123-4567, what is SGD?"),
    ("phone", "Reach me on 555.123.4567 regarding batch normalization."),
]


def main() -> None:
    from pii_guard import sanitize_for_outbound, rotation_warning

    failures = []

    print("=" * 78)
    print("PII GUARD REGRESSION")
    print("=" * 78)

    # --- Must survive -------------------------------------------------------
    print("\n1. TASK-ESSENTIAL CONTENT MUST SURVIVE")
    for q in MUST_SURVIVE:
        clean, findings = sanitize_for_outbound(q)
        ok = clean == q and not findings
        if not ok:
            failures.append(f"damaged: {q!r} -> {clean!r} {findings}")
        print(f"  [{'PASS' if ok else 'FAIL'}] {q[:64]}")

    # --- Must redact --------------------------------------------------------
    print("\n2. PII MUST BE REDACTED")
    for kind, q in MUST_REDACT:
        clean, findings = sanitize_for_outbound(q)
        redacted = any(f["kind"] == kind for f in findings)
        # The original value must not survive
        survived = False
        if kind == "email":
            survived = "@" in clean and "[" not in clean.split("@")[0][-8:]
        elif kind == "phone":
            survived = "4567" in clean
        elif kind == "secret":
            survived = "abc123XYZ789" in clean or "AbCdEf1234567890" in clean
        ok = redacted and not survived and clean != q
        if not ok:
            failures.append(f"not redacted [{kind}]: {q!r} -> {clean!r}")
        kinds = {f["kind"] for f in findings}
        print(f"  [{'PASS' if ok else 'FAIL'}] {kind:7} -> {clean[:58]}  {kinds}")

    # --- Findings must never echo the secret ---------------------------------
    print("\n3. FINDINGS MUST NOT ECHO THE SECRET")
    for kind, q in MUST_REDACT:
        _, findings = sanitize_for_outbound(q)
        blob = json.dumps(findings)
        leak = ("abc123XYZ789" in blob or "AbCdEf1234567890" in blob
                or "john.smith@example.com" in blob or "4567" in blob)
        ok = not leak
        if not ok:
            failures.append(f"findings leaked a value: {q!r}")
        print(f"  [{'PASS' if ok else 'FAIL'}] {kind:7} findings carry placeholder+length only")

    # --- Rotation warning fires for secrets, not for benign ------------------
    print("\n4. ROTATION WARNING")
    _, f1 = sanitize_for_outbound(MUST_REDACT[0][1])
    w1 = rotation_warning(f1)
    ok1 = w1 is not None and "rotate" in w1 and "abc123XYZ789" not in w1
    _, f2 = sanitize_for_outbound("According to Bishop, what is the kernel trick?")
    ok2 = rotation_warning(f2) is None
    print(f"  [{'PASS' if ok1 else 'FAIL'}] warns on secret, without echoing it")
    print(f"  [{'PASS' if ok2 else 'FAIL'}] silent on benign question")

    # --- Structure preservation ---------------------------------------------
    print("\n5. QUESTION STRUCTURE PRESERVED")
    q = "My email is john@example.com and my phone is 555-123-4567. Explain SGD."
    clean, findings = sanitize_for_outbound(q)
    ok = "[EMAIL_1]" in clean and "[PHONE_1]" in clean and "Explain SGD." in clean
    if not ok:
        failures.append(f"structure lost: {clean!r}")
    print(f"  [{'PASS' if ok else 'FAIL'}] placeholders in place, task intact")
    print(f"         {clean}")

    # --- Summary -------------------------------------------------------------
    total = len(MUST_SURVIVE) + len(MUST_REDACT) * 2 + 2 + 1
    print()
    print("=" * 78)
    print(f"RESULT: {'ALL PASS' if not failures else f'{len(failures)} FAILURES'}")
    print("=" * 78)
    for f in failures:
        print(f"  {f}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
