"""Why do the generator failures happen? Three tests.

T1  Model-invariance: which facts fail on every model tested?
T2  Evidence presence: is the fact's content inside its adjudicated `anchor_text`?
    - anchor_text is the verbatim span the dataset adjudicated as carrying the fact,
      so this needs no index load and cannot suffer a keyspace mismatch.
T3  Same, against the full chunk body via `chunk_position` (index into all_chunks).

Run: .venv/Scripts/python.exe evaluation/suite/generator_failure_why.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
ARMS = [
    ("4o-mini", "atomic_gen_norefine_enumerate_k20_2026-09-26.json"),
    ("oss-20b", "atomic_gen_gptoss20b_norefine_enumerate_k20_2026-10-07.json"),
    ("nem-550b", "atomic_gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json"),
]
ARM = "corrective_prioritized_norefine_enumerate"
STOP = frozenset("the a an of to in is are and or for with that this it as be by on at from not no all any".split())


def toks(s):
    return {t for t in re.findall(r"[a-z0-9]+", str(s).lower()) if len(t) > 2 and t not in STOP}


def cov(want, have):
    return len(want & have) / len(want) if want else 0.0


def main() -> None:
    man = json.loads((ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8"))
    stmt, anchor_text, positions = {}, {}, {}
    for case in man["cases"]:
        for f in case.get("required_facts") or []:
            stmt[f["fact_id"]] = f["statement"]
            anchor_text[f["fact_id"]] = " ".join(a.get("anchor_text") or "" for a in (f.get("gold_anchors") or []))
            positions[f["fact_id"]] = [a.get("chunk_position") for a in (f.get("gold_anchors") or [])]

    failures = {}
    for label, fname in ARMS:
        p = RESULTS / fname
        if not p.exists():
            continue
        rep = json.loads(p.read_text(encoding="utf-8"))
        failures[label] = {
            f["fact_id"] for r in rep["rows"] if r["arm"] == ARM
            for f in (r.get("per_fact") or [])
            if f.get("state") != "supported" and f.get("anchor_in_context")
        }

    print("=" * 76)
    print("T1  MODEL-INVARIANCE")
    print("=" * 76)
    for k, v in failures.items():
        print(f"  {k:10} {len(v)}")
    allf = set.intersection(*failures.values())
    union = set.union(*failures.values())
    print(f"\n  fail on ALL : {len(allf)}")
    print(f"  fail on ANY : {len(union)}")
    print(f"  model-specific: {len(union - allf)}")

    from graph import all_chunks

    print()
    print("=" * 76)
    print("T2  COVERAGE OF THE FACT INSIDE ITS ADJUDICATED anchor_text")
    print("=" * 76)
    b2 = {"strong": [], "weak": [], "none": []}
    for fid in sorted(union):
        c = cov(toks(stmt.get(fid, "")), toks(anchor_text.get(fid, "")))
        k = "strong" if c >= 0.8 else "weak" if c >= 0.5 else "none"
        b2[k].append(fid)
        print(f"  [{'ALL' if fid in allf else 'any':3}] {fid:12} anchor_text_cov={c:.2f}  {stmt.get(fid,'')[:58]}")
    print()
    for k, v in b2.items():
        print(f"  {k:7} {len(v):3}/{len(union)}")

    print()
    print("=" * 76)
    print("T3  COVERAGE AGAINST THE FULL CHUNK BODY (via chunk_position)")
    print("=" * 76)
    for fid in sorted(allf):
        w = toks(stmt.get(fid, ""))
        best, at = 0.0, None
        for pos in positions.get(fid, []):
            if isinstance(pos, int) and 0 <= pos < len(all_chunks):
                c = cov(w, toks(all_chunks[pos].page_content))
                if c > best:
                    best, at = c, pos
        print(f"  {fid:12} chunk_cov={best:.2f} (pos {at})  {stmt.get(fid,'')[:56]}")

    print()
    print("=" * 76)
    print("T4  THE 6 MODEL-INVARIANT FAILURES, IN FULL")
    print("=" * 76)
    for fid in sorted(allf):
        print(f"\n  {fid}")
        print(f"    fact : {stmt.get(fid,'')}")
        print(f"    anchor_text: {anchor_text.get(fid,'')[:300]}")


if __name__ == "__main__":
    main()
