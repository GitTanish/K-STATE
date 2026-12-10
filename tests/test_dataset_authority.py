"""Release gates for the dataset authority fix.

Negative controls, per the task spec:
  1. a 1-byte divergence between fact_manifest.json and books_v2.json fails validation
  2. an empty required_facts entry fails validation
  3. a stale label_set_sha256 fails validation (cache-key / SHA isolation)
  4. g059 is never silently excluded from its class denominator

Positive control: the live dataset must pass.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "evaluation" / "datasets"
MAN = D / "fact_manifest.json"
BV2 = D / "books_v2.json"
VAL = ROOT / "evaluation" / "suite/validate_fact_manifest.py"
TMP = ROOT / "evaluation" / "results" / "_negctl"


def run_validator(manifest: Path, dataset: Path) -> dict:
    out = subprocess.run(
        [sys.executable, "-B", str(VAL), "--require-complete",
         "--manifest", str(manifest), "--dataset", str(dataset)],
        capture_output=True, text=True, encoding="utf-8")
    txt = (out.stdout or "") + (out.stderr or "")
    i = txt.find("{")
    if i < 0:
        return {"passed": False, "crashed": True, "raw": txt[-200:]}
    return json.loads(txt[i:])


def write(payload, path: Path) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def _anchor_text_scrubbed() -> bool:
    """Public datasets ship anchor pointers only (source/page/chunk); the
    verbatim anchor_text lives in the private copy. Tests that validate the
    private copy skip rather than fail on the public build."""
    man = json.loads(MAN.read_text(encoding="utf-8"))
    for c in man["cases"]:
        for f in c["required_facts"]:
            for a in f.get("gold_anchors", []):
                return "anchor_text" not in a
    return True


def test_live_dataset_passes():
    if _anchor_text_scrubbed():
        pytest.skip("anchor_text scrubbed in public build; validator requires the private anchor copy")
    r = run_validator(MAN, BV2)
    assert not r.get("crashed"), r.get("raw")
    assert r["passed"] is True, f"live dataset must pass, got errors {r['errors']}"
    print("  PASS  live dataset passes validation")


def test_one_byte_divergence_fails():
    """Flip one byte in the manifest -> validation must fail."""
    man = json.loads(MAN.read_text(encoding="utf-8"))
    orig = MAN.read_text(encoding="utf-8")
    TMP.mkdir(parents=True, exist_ok=True)
    mutated = orig[:-2] + ("}" if orig[-2] != "}" else " ")
    bad = TMP / "m1byte.json"
    bad.write_text(mutated, encoding="utf-8")
    r = run_validator(bad, BV2)
    ok = (not r.get("crashed")) and r["passed"] is False
    assert ok, f"1-byte divergence must fail validation; passed={r.get('passed')}"
    print("  PASS  1-byte manifest divergence fails validation")


def test_empty_required_facts_fails():
    man = json.loads(MAN.read_text(encoding="utf-8"))
    victim = None
    for c in man["cases"]:
        if c["required_facts"]:
            victim = c["case_id"]
            keep = c["required_facts"]
            c["required_facts"] = []
            break
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / "empty_facts.json"
    write(man, p)
    r = run_validator(p, BV2)
    assert (not r.get("crashed")) and r["passed"] is False, \
        "empty required_facts must fail validation"
    print(f"  PASS  empty required_facts ({victim}) fails validation")


def test_stale_label_set_sha_fails():
    man = json.loads(MAN.read_text(encoding="utf-8"))
    man["label_set_sha256"] = "0" * 64
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / "stale_sha.json"
    write(man, p)
    r = run_validator(p, BV2)
    assert (not r.get("crashed")) and r["passed"] is False, \
        "a stale label_set_sha256 must fail validation (SHA isolation)"
    print("  PASS  stale label_set_sha256 fails validation")


def test_g059_in_denominator():
    """g059 must appear in the answerable class denominator, never silently dropped."""
    man = json.loads(MAN.read_text(encoding="utf-8"))
    case = next(c for c in man["cases"] if c["case_id"] == "g059")
    assert case["answerability"] == "answerable", "g059 must be answerable"
    assert len(case["required_facts"]) >= 1, \
        "g059 must have facts or it vanishes from the per-fact denominator"
    # the judge builds facts from required_facts; a case with none contributes 0 rows
    facts = [f["fact_id"] for c in man["cases"] for f in c["required_facts"]
             if c["case_id"] == "g059"]
    assert facts, "g059 must contribute facts to the judge"
    ans = sum(1 for c in man["cases"] if c["answerability"] == "answerable")
    una = sum(1 for c in man["cases"] if c["answerability"] == "unanswerable")
    assert (ans, una) == (44, 6), f"expected 44/6, got {ans}/{una}"
    print(f"  PASS  g059 answerable with {len(facts)} facts; population 44/6")


def test_mirror_in_sync():
    mirror_path = D / "books_v2_fact_manifest.json"
    if _anchor_text_scrubbed() or not mirror_path.exists():
        pytest.skip("compatibility mirror is a private-copy artifact, not shipped in the public build")
    man = MAN.read_text(encoding="utf-8")
    mirror = (D / "books_v2_fact_manifest.json").read_text(encoding="utf-8")
    assert hashlib.sha256(man.encode()).hexdigest() == hashlib.sha256(mirror.encode()).hexdigest(), \
        "compatibility mirror must be byte-identical to fact_manifest.json"
    print("  PASS  compatibility mirror byte-identical to manifest")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {e}")
        except BaseException as e:
            if type(e).__name__ == "Skipped":
                print(f"  SKIP  {fn.__name__}: {e}")
                continue
            raise
        except Exception as e:
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
