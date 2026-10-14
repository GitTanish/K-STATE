"""Three free computations that set the probe's design.

F1  THE 137->85 FUNNEL. What the other 52 anchors are determines every
    "manifest health" percentage quoted from here on.
F2  MUTANT DECOMPOSITION by mutation type. Empty mutants show twin-high and delta ~ 0
    (authoring failure); real misses show twin-high and delta large (verifier failure).
    Arithmetic check from the discussion: ~17 at ~0.75 plus ~25 at ~0.15 reproduces the
    0.384 mean exactly, so the mean cannot distinguish the populations.
F3  PROPOSER RECALL. For each present-evidence fact, does deterministic best-witness
    retrieval (content-word overlap of the fact statement against each context chunk)
    surface the chunk that actually contains the anchor? If recall is high,
    propose-then-verify is viable regardless of citation behaviour.

Run: .venv/Scripts/python.py proposer_and_mutants.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
SPAN = json.loads((R / "span_population_2026-10-12.json").read_text(encoding="utf-8"))
MUT = json.loads((R / "mutation_negatives_2026-10-12.json").read_text(encoding="utf-8"))

from source_search import load, _norm  # noqa: E402
BOOKS = load()
CORPUS = {k: " ".join(_norm("\n".join(v["pages"])).split()).lower()
          for k, v in BOOKS.items()}
ALL = " || ".join(CORPUS.values())


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


def cwords(s):
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which",
            "we", "can", "must", "not", "no", "if", "then", "than", "each", "one"}
    return [w for w in re.sub(r"[^a-z0-9 ]+", " ", cf(s)).split()
            if w not in stop and len(w) > 2]


mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
gate_cases = {c["case_id"] for c in CTX["cases"]}
gate_chunks = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
gate_state = {cid: cf(v["text"]) for cid, v in CTX["contexts"].items()}

# ------------------------------------------------------------------ F1 funnel
print("=" * 100)
print("F1 - THE 137 -> 85 FUNNEL, with the corner number")
print("=" * 100)
all_anc = []
for cid, facts in mf.items():
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            all_anc.append({"case": cid, "fact": f["fact_id"],
                            "raw": a.get("anchor_text") or a.get("text") or "",
                            "src": a.get("source"), "page": a.get("page"),
                            "anchor": a})
N = len(all_anc)
header = [u for u in all_anc if " ".join(u["raw"].split()).startswith("[")]
nonheader = [u for u in all_anc if u not in header]
short = [u for u in nonheader if len(" ".join(u["raw"].split())) < 25]
longok = [u for u in nonheader if u not in short]
off = [u for u in longok if u["case"] not in gate_cases]
univ = [u for u in longok if u["case"] in gate_cases]

print(f"  manifest gold anchors (total)                       : {N}")
print(f"    - header-marker anchors ('[book1 | section: ...') : {len(header)}")
print(f"    - non-header, shorter than 25 chars               : {len(short)}")
print(f"    - non-header >=25 chars, case not in gate set     : {len(off)}")
print(f"  = PINNED UNIVERSE (non-header, >=25, in gate cases) : {len(univ)}")
print(f"  funnel check: {len(header)}+{len(short)}+{len(off)}+{len(univ)} = "
      f"{len(header)+len(short)+len(off)+len(univ)} (total {N})")
print()
print(f"  so 137 - 85 = {N - len(univ)} comprised of {len(header)} header markers, "
      f"{len(short)} short fragments, {len(off)} off-gate")
print()
print("  header-marker anchor examples (they are structural labels, not spans):")
for u in header[:4]:
    print(f"     {u['case']}/{u['fact']}: {' '.join(u['raw'].split())[:78]!r}")
print()
print("  short-fragment examples (<25 chars, not mineable):")
for u in short[:4]:
    print(f"     {u['case']}/{u['fact']}: {' '.join(u['raw'].split())[:78]!r}")
print()
hdr_books = Counter(re.match(r"\[(book[123])", u["raw"].strip()).group(1)
                    for u in header
                    if re.match(r"\[(book[123])", u["raw"].strip()))
print(f"  header markers by book: {dict(hdr_books)}")
print("  >> header markers are an extraction artefact of the anchor builder (a section")
print("     caption captured as the span), not authored prose. They are recoverable by")
print("     re-extracting the span under the caption.")

# ------------------------------------------------------- F2 mutant decomposition
print()
print("=" * 100)
print("F2 - MUTANT DECOMPOSITION: pair-delta by mutation type")
print("=" * 100
      )
rows = SPAN["per_call_rows"]
mut_claim: Dict[str, List[float]] = defaultdict(list)
twin: Dict[str, List[float]] = defaultdict(list)
for r in rows:
    if r["stratum"] == "MUTANT_CLAIM":
        mut_claim[r["claim"]].append(r["verdict"])
    elif r["stratum"] == "MUTANT_TWIN":
        twin[r["claim"]].append(r["verdict"])

# join log claims to mutant metadata by the claim text
by_claim = {m["judged_claim"][:200]: m for m in MUT["negatives"]}
joined = []
for claim, vals in mut_claim.items():
    m = by_claim.get(claim)
    if not m:
        continue
    twin_vals = twin.get(m["expected_evidence"][:200], [])
    if not twin_vals:
        continue
    joined.append({
        "mut_id": m["case_id"], "mutation": m["mutation"],
        "mutant": sum(vals) / len(vals),
        "twin": sum(twin_vals) / len(twin_vals),
        "delta": sum(twin_vals) / len(twin_vals) - sum(vals) / len(vals),
    })
print(f"  mutant/twin pairs joined: {len(joined)} (of {len(mut_claim)} mutant claims)")
print()
print(f"  {'mutation':<14}{'n':>4}{'mutant':>9}{'twin':>8}{'delta':>8}{'empty?':>9}")
by_type: Dict[str, list] = defaultdict(list)
for j in joined:
    by_type[j["mutation"]].append(j)
for t, v in sorted(by_type.items(), key=lambda x: -len(x[1])):
    mm = sum(x["mutant"] for x in v) / len(v)
    tt = sum(x["twin"] for x in v) / len(v)
    dd = sum(x["delta"] for x in v) / len(v)
    empt = sum(1 for x in v if x["delta"] < 0.1 and x["twin"] >= 0.6)
    print(f"  {t:<14}{len(v):>4}{mm:>9.3f}{tt:>8.3f}{dd:>8.3f}{empt:>9}")
print()
em = [j for j in joined if j["delta"] < 0.1 and j["twin"] >= 0.6]
real = [j for j in joined if j["delta"] >= 0.1]
print(f"  DISCRIMINATED (twin high, mutant low, delta>=0.1) : {len(real)}")
print(f"  UNDISCRIMINATED (delta<0.1, twin high)           : {len(em)}")
if em:
    e = sum(x["delta"] for x in em) / len(em)
    r_ = sum(x["delta"] for x in real) / len(real)
    print(f"     discriminated   mean delta {r_:.3f}  <- the verifier CAUGHT these")
    print(f"     undiscriminated mean delta {e:.3f}  <- twin and mutant read alike")
    print(f"     arithmetic check: {len(em)}x{e:.3f} + {len(real)}x{r_:.3f} = "
          f"{len(em) * e + len(real) * r_:.3f} "
          f"(pooled mutant mean {sum(x['mutant'] for x in joined)/len(joined):.3f})")
print()
print("  >> delta = twin - mutant. A LARGE delta means the verifier read the true twin")
print("     high and the mutated claim low: a correct catch, not a miss.")
print()
print("  examples of each:")
for lbl, grp in (("UNDISCRIMINATED", em[:3]), ("DISCRIMINATED (caught)", real[:3])):
    print(f"    {lbl}:")
    for j in grp:
        print(f"       {j['mut_id']} [{j['mutation']}] twin={j['twin']:.2f} "
              f"mutant={j['mutant']:.2f} delta={j['delta']:+.2f}")

# ------------------------------------------------------------- F3 proposer recall
print()
print("=" * 100)
print("F3 - PROPOSER RECALL: does best-witness retrieval surface the anchor's chunk?")
print("=" * 100)
print("  scorer: content-word overlap of the FACT STATEMENT against each context chunk;")
print("  the proposer's job is to rank the chunk that contains the anchor first.")
print()
top1 = top3 = tot = 0
by_stratum = Counter()
by_stratum_hit = Counter()
for u in univ:
    lo = cf(u["raw"])
    if not (u["case"] in gate_state and (lo in gate_state[u["case"]]
                                         or any(lo in cf(c) for c in gate_chunks[u["case"]]))):
        continue
    stmt = next((f["statement"] for f in mf[u["case"]] if f["fact_id"] == u["fact"]), "")
    if not stmt:
        continue
    w = set(cwords(stmt))
    if not w:
        continue
    chunks = gate_chunks[u["case"]]
    scored = []
    for i, c in enumerate(chunks):
        cw = set(cwords(c))
        inter = len(w & cw)
        prec = inter / len(w) if w else 0
        scored.append((prec, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    # which chunk contains the anchor?
    hit_idx = next((i for i, c in enumerate(chunks) if lo in cf(c)), None)
    if hit_idx is None:
        continue
    tot += 1
    rank = [i for _, i in scored].index(hit_idx) + 1
    if rank == 1:
        top1 += 1
        by_stratum_hit["top1"] += 0
    if rank <= 3:
        top3 += 1
    stratum = ("CLEAN" if (lo in ALL) else "RENDERING")
    by_stratum[stratum] += 1
    if rank == 1:
        by_stratum_hit[stratum] += 1
print(f"  present-evidence facts evaluated: {tot}")
print(f"  anchor's chunk ranked #1 : {top1}/{tot} = {top1/tot:.0%}")
print(f"  anchor's chunk in top-3  : {top3}/{tot} = {top3/tot:.0%}")
print(f"  by stratum: " + ", ".join(
    f"{k} recall@1={by_stratum_hit[k]}/{by_stratum[k]}"
    f"={by_stratum_hit[k]/by_stratum[k]:.0%}"
    for k in sorted(by_stratum)))
print()
print("  >> if recall@1 is high, propose-then-verify is viable no matter what the")
print("     generator's citation behaviour turns out to be. If low, the fork tilts")
print("     before a single generation is spent.")

(R / "proposer_and_mutants_2026-10-12.json").write_text(json.dumps({
    "funnel": {"total_anchors": N, "header_marker": len(header),
               "short_lt_25": len(short), "off_gate": len(off),
               "pinned_universe": len(univ),
               "check": len(header) + len(short) + len(off) + len(univ)},
    "mutant_decomposition": {
        "joined_pairs": len(joined),
        "authoring_failures": len(em), "verifier_misses": len(real),
        "by_type": {t: {"n": len(v),
                        "mean_mutant": round(sum(x["mutant"] for x in v) / len(v), 4),
                        "mean_twin": round(sum(x["twin"] for x in v) / len(v), 4),
                        "mean_delta": round(sum(x["delta"] for x in v) / len(v), 4)}
                    for t, v in by_type.items()},
    },
    "proposer_recall": {"evaluated": tot, "top1": top1, "top3": top3,
                        "recall_at_1": round(top1 / tot, 4) if tot else None,
                        "recall_at_3": round(top3 / tot, 4) if tot else None,
                        "by_stratum": {k: {"n": by_stratum[k],
                                           "top1": by_stratum_hit[k]}
                                       for k in sorted(by_stratum)}},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {R / 'proposer_and_mutants_2026-10-12.json'}")
