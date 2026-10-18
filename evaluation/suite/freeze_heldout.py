"""Held-out freeze machinery (two phases, human review in between).

    --prep      decisions JSON  -> frozen k=12 contexts + context-label sheet (pass 3)
    --finalize  labels JSON     -> evaluation/datasets/heldout_v1.json + .sha256 sidecar

Safeguards (required by review directive):
  - stable candidate IDs, KEEP/EDIT/REJECT per candidate (from the worksheet);
  - edits preserve the original candidate (original_question kept beside the
    adjudicated question in the frozen artifact);
  - context labels (FULL/PARTIAL/UNSUPPORTED) are stored SEPARATELY from corpus
    answerability (answerable / unanswerable);
  - --prep refuses if any case is undecided, a question is empty, a positive has
    no facts, or an anchor is not a byte-exact substring of its chunk;
  - --finalize refuses if any accepted case lacks a context label;
  - the confirmatory run consumes ONLY heldout_v1.json and verifies it against
    the .sha256 sidecar (hash of the exact file bytes).

Context building is the SAME predicate as the dev cohort: hybrid_search(question,
k=12)[:12], chunks joined with "\n\n" (parity with gate_repro_harness.py:152-173).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

K_CONTEXT = 12
LABELS = {"FULL", "PARTIAL", "UNSUPPORTED"}
CANDIDATES = ROOT / "evaluation" / "datasets" / "heldout_candidates_2026-10-17.json"
PRE = ROOT / "evaluation" / "review" / "heldout_contexts_pre.json"
LABELS_HTML = ROOT / "evaluation" / "review" / "heldout_labels.html"
FROZEN = ROOT / "evaluation" / "datasets" / "heldout_v1.json"
STATS = ROOT / "evaluation" / "review" / "heldout_review_stats.md"


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def die(msg: str) -> None:
    raise SystemExit("REFUSING: " + msg)


# ------------------------------------------------------------------- loading

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def all_candidates(cand: dict):
    for n in cand["negatives_swap"]:
        yield "heldout_swap", n
    for n in cand["negatives_gap"]:
        yield "heldout_gap", n
    for p in cand["positives"]:
        yield "heldout_positive", p


def resolve(cand: dict, decisions: dict, swap_q: dict) -> list[dict]:
    """Apply KEEP/EDIT/REJECT -> list of accepted cases with adjudicated fields."""
    missing = [c["case_id"] for _, c in all_candidates(cand)
               if c["case_id"] not in decisions
               or decisions[c["case_id"]].get("decision") not in ("KEEP", "EDIT", "REJECT")]
    if missing:
        die(f"{len(missing)} case(s) undecided: {', '.join(missing)}")
    accepted = []
    for kind, c in all_candidates(cand):
        cid = c["case_id"]
        d = decisions[cid]
        if d["decision"] == "REJECT":
            continue
        question = (d.get("question") or "").strip()
        if not question:
            die(f"{cid} accepted but has an empty question")
        rec = {
            "case_id": cid, "class": kind,
            "corpus_answerability": c.get("answerability", "unanswerable"),
            "original_question": c.get("question"), "question": question,
            "review_decision": d["decision"], "review_note": (d.get("note") or "").strip(),
            "question_provenance": "nim-drafted",  # gaps/positives drafted by NIM in bootstrap
            "reviewer_edited": d["decision"] == "EDIT",
        }
        if kind == "heldout_swap":
            src = (swap_q.get(cid, {}) or {}).get("question_prefill_source") or "nim-drafted"
            rec["question_provenance"] = "hand-written" if str(src).startswith("hand") else "nim-drafted"
            rec.update({"mutation": c["mutation"], "what": c["what"],
                        "judged_claim": c["judged_claim"],
                        "expected_evidence": c["expected_evidence"],
                        "derived_from": c.get("derived_from"),
                        "source_book": c.get("source_book"),
                        "source_page": c.get("source_page"),
                        "prefill": (swap_q.get(cid, {}) or {}).get("question")})
        elif kind == "heldout_gap":
            rec.update({"absent_term_counts": c["absent_term_counts"],
                        "adjacency_anchor": c["adjacency_anchor"]})
        else:
            facts = [f.strip() for f in (d.get("required_facts") or []) if f.strip()]
            anchors = [a.strip() for a in (d.get("anchors") or []) if a.strip()]
            if not facts:
                die(f"{cid} accepted but has no required facts")
            if not anchors:
                die(f"{cid} accepted but has no anchors")
            bad = [a for a in anchors if a not in c["chunk_text"]]
            if bad:
                die(f"{cid} anchor(s) not byte-exact substrings of the chunk: "
                    + " | ".join(b[:60] for b in bad))
            short = [a for a in anchors if len(a) < 40]
            if short:
                print(f"  WARN {cid}: anchor(s) < 40 chars kept: {short}")
            rec.update({"source_book": c["source_book"], "page": c["page"],
                        "chunk_id": c["chunk_id"], "chunk_text": c["chunk_text"],
                        "required_facts": facts,
                        "anchors": [{"anchor_text": a} for a in anchors]})
        accepted.append(rec)
    # recorded review policy: one accepted case per source span (three slots on one
    # sentence is one data point, not three, and would distort the quoted n)
    groups: dict = {}
    for r in accepted:
        if r["class"] == "heldout_swap":
            groups.setdefault(norm(r["expected_evidence"]), []).append(r["case_id"])
    dupes = [v for v in groups.values() if len(v) > 1]
    if dupes:
        die("overlapping swap spans accepted (policy: keep one per span): "
            + " ; ".join(", ".join(v) for v in dupes))
    return accepted


# ------------------------------------------------------------------ contexts

def build_contexts(accepted: list[dict]) -> dict:
    from graph import hybrid_retriever

    ctx = {}
    for rec in accepted:
        q = rec["question"]
        docs = hybrid_retriever.hybrid_search(q, k=K_CONTEXT)[:K_CONTEXT]
        text = "\n\n".join(d.page_content for d in docs)
        entry = {"sha256": sha256_text(text), "n_chunks": len(docs),
                 "text_len": len(text), "text": text,
                 "text_head": text[:400], "text_tail": text[-400:]}
        if rec["class"] == "heldout_swap":
            probe = None
            for n in (len(rec["expected_evidence"]), 200, 120, 80):
                if n and norm(rec["expected_evidence"][:n]) in norm(text):
                    probe = f"matched prefix len {n}"
                    break
            entry["original_in_context_probe"] = probe or "no match (full/200/120/80)"
        if rec["class"] == "heldout_positive":
            rank = next((i for i, d in enumerate(docs)
                         if d.page_content == rec["chunk_text"]), None)
            entry["gold_chunk_rank"] = rank
        ctx[rec["case_id"]] = entry
        flag = ""
        if rec["class"] == "heldout_swap":
            flag = f" | original_in_context={entry['original_in_context_probe']}"
        if rec["class"] == "heldout_positive":
            flag = f" | gold_rank={entry['gold_chunk_rank']}"
        print(f"  froze {rec['case_id']}: {len(docs)} chunks, {len(text)} chars{flag}")
    return ctx


# --------------------------------------------------------------------- prep

def prep(args) -> None:
    cand = load_json(Path(args.candidates))
    decisions = load_json(Path(args.decisions))
    swap_q = {}
    if args.swap_questions and Path(args.swap_questions).exists():
        swap_q = {q["case_id"]: q for q in load_json(Path(args.swap_questions))["questions"]}
    accepted = resolve(cand, decisions["decisions"], swap_q)
    dec = decisions["decisions"]
    n_swap = sum(1 for r in accepted if r["class"] == "heldout_swap")
    n_gap = sum(1 for r in accepted if r["class"] == "heldout_gap")
    n_pos = sum(1 for r in accepted if r["class"] == "heldout_positive")
    adjudication = {
        "counts": {k: sum(1 for d in dec.values() if d["decision"] == k)
                   for k in ("KEEP", "EDIT", "REJECT")},
        "provenance_of_accepted": {
            "nim-drafted": sum(1 for r in accepted if r["question_provenance"] == "nim-drafted"),
            "hand-written": sum(1 for r in accepted if r["question_provenance"] == "hand-written"),
        },
        "reviewer_edited_questions": sum(1 for r in accepted if r["reviewer_edited"]),
        "rejected": [cid for cid, d in dec.items() if d["decision"] == "REJECT"],
    }
    print(f"accepted {n_swap} swaps + {n_gap} gaps + {n_pos} positives = {len(accepted)}; "
          f"adjudication {adjudication['counts']}; "
          f"reviewer-edited questions {adjudication['reviewer_edited_questions']}")
    for a in accepted:
        if a["class"] == "heldout_swap" and not a["prefill"]:
            print(f"  WARN {a['case_id']}: no swap-question prefill recorded")
    ctx = build_contexts(accepted)
    payload = {
        "created": datetime.now(timezone.utc).isoformat(),
        "k_context": K_CONTEXT,
        "n_cases": len(accepted),
        "protocol_note": "Contexts are the FROZEN inputs, built once by the held-out "
                         "freeze (same predicate as gate_repro_harness: hybrid k=12, "
                         "joined '\\n\\n'). Pass 3: human-verified context labels "
                         "FULL/PARTIAL/UNSUPPORTED, stored separately from corpus "
                         "answerability. Questions are agent-drafted and human-adjudicated; "
                         "per-case provenance and the KEEP/EDIT/REJECT counts are recorded "
                         "in adjudication and must be disclosed when quoted. Negative-class "
                         "definition: a held-out swap negative is negative ONLY relative to "
                         "the frozen k=12 retrieval context; if that context contains the "
                         "original wording it may answer the question by contradiction, and "
                         "such a case is not a valid gate negative (same predicate gap as "
                         "the live-run record).",
        "candidates_file": str(Path(args.candidates)),
        "decisions_file": str(Path(args.decisions)),
        "adjudication": adjudication,
        "cases": accepted,
        "contexts": ctx,
    }
    PRE.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {PRE}")
    render_labels_html(payload)
    print(f"wrote {LABELS_HTML}")


def render_labels_html(payload: dict) -> None:
    cases = json.dumps(payload["cases"], ensure_ascii=False)
    ctxs = json.dumps({k: {kk: v[kk] for kk in ("sha256", "n_chunks", "text_len", "text",
                                                 "original_in_context_probe", "gold_chunk_rank")
                           if kk in v} for k, v in payload["contexts"].items()},
                      ensure_ascii=False)
    html = LABELS_TEMPLATE.replace("__CASES__", cases).replace("__CTXS__", ctxs)
    LABELS_HTML.write_text(html, encoding="utf-8")


# ----------------------------------------------------------------- finalize

def finalize(args) -> None:
    pre = load_json(PRE)
    labels = load_json(Path(args.labels))
    lab = labels["labels"]
    accepted = pre["cases"]
    accepted_ids = [c["case_id"] for c in accepted]
    missing = [cid for cid in accepted_ids
               if cid not in lab or lab[cid].get("label") not in LABELS]
    if missing:
        die(f"{len(missing)} accepted case(s) lack a context label: {', '.join(missing)}")
    cases = []
    for c in accepted:
        cid = c["case_id"]
        rec = dict(c)
        rec["context_label"] = lab[cid]["label"]
        rec["context_label_note"] = (lab[cid].get("note") or "").strip()
        rec["context_sha256"] = pre["contexts"][cid]["sha256"]
        cases.append(rec)
    payload = {
        "created": datetime.now(timezone.utc).isoformat(),
        "k_context": pre["k_context"],
        "n_cases": len(cases),
        "protocol_note": "FROZEN held-out confirmatory artifact. Confirmatory runs "
                         "consume ONLY this file and verify it against "
                         "heldout_v1.sha256 (sha256 of the exact file bytes). "
                         "context_label (FULL/PARTIAL/UNSUPPORTED) is the human-verified "
                         "context-answerability label; corpus_answerability is the "
                         "corpus-level truth and is deliberately kept separate. Questions "
                         "are agent-drafted and human-adjudicated; record provenance and "
                         "the KEEP/EDIT/REJECT counts (adjudication block) whenever these "
                         "cases are quoted.",
        "counts": {
            "n_swap": sum(1 for c in cases if c["class"] == "heldout_swap"),
            "n_gap": sum(1 for c in cases if c["class"] == "heldout_gap"),
            "n_positive": sum(1 for c in cases if c["class"] == "heldout_positive"),
            "labels": {l: sum(1 for c in cases if c["context_label"] == l)
                       for l in sorted(LABELS)},
            "corpus": {"answerable": sum(1 for c in cases if c["corpus_answerability"] == "answerable"),
                       "unanswerable": sum(1 for c in cases if c["corpus_answerability"] == "unanswerable")},
            "adjudication": pre.get("adjudication", {}),
        },
        "sources": {"candidates": pre["candidates_file"], "decisions": pre["decisions_file"],
                    "labels": str(Path(args.labels)), "contexts_pre": str(PRE)},
        "cases": cases,
        "contexts": pre["contexts"],
    }
    FROZEN.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    digest = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    side = FROZEN.with_suffix(".sha256")
    side.write_text(f"{digest}  {FROZEN.name}\n", encoding="utf-8")
    print(f"wrote {FROZEN}")
    print(f"wrote {side} ({digest[:16]}...)")
    print(f"counts: {json.dumps(payload['counts'], ensure_ascii=False)}")
    write_stats(pre, payload)


def write_stats(pre: dict, payload: dict) -> None:
    adj, c = pre.get("adjudication", {}), payload["counts"]
    counts = adj.get("counts", {})
    total = sum(counts.values())
    lines = [
        f"# Held-out set review stats ({payload['created'][:10]})",
        "",
        "Questions were agent-drafted (NIM gpt-oss-20b, plus one hand-written by the "
        "agent); the human reviewer verified/adjudicated every case. Disclose as: "
        f"agent-drafted, human-verified, KEEP {counts.get('KEEP', '?')} / "
        f"EDIT {counts.get('EDIT', '?')} / REJECT {counts.get('REJECT', '?')} "
        f"of {total} candidates.",
        "",
        f"- accepted: {c['n_swap']} swaps + {c['n_gap']} gaps + {c['n_positive']} positives",
        f"- reviewer edited the question on {adj.get('reviewer_edited_questions', '?')} accepted case(s)",
        f"- provenance of accepted questions: {adj.get('provenance_of_accepted', {})}",
        f"- context labels (human-verified): {c['labels']}",
        f"- corpus truth: {c['corpus']}",
        f"- rejected: {', '.join(adj.get('rejected', [])) or 'none'}",
        "",
        "Negative-class definition: held-out swap negatives are negative ONLY relative to "
        "the frozen k=12 retrieval context. If a frozen context contains the original "
        "wording, the question may be answerable by contradiction, and the case is not a "
        "valid gate negative (same predicate gap as the live-run record).",
        "",
        "Power note: with 12-14 negatives, 0 gate errors still bounds the false-accept "
        "rate at roughly <=22% (binomial, one-sided 95%). That is a dev signal, not "
        "certification.",
        "",
    ]
    STATS.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {STATS}")


LABELS_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>held-out context labels (pass 3)</title>
<style>
 body{font:14px/1.5 "Segoe UI",system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1c1f24}
 header{position:sticky;top:0;background:#1c1f24;color:#eee;padding:10px 16px;z-index:9}
 header b{color:#7fd1ae} #progress{margin-left:16px}
 button{margin:8px 16px;padding:6px 14px}
 .card{background:#fff;border:1px solid #d7dbe0;border-radius:6px;margin:8px 16px;padding:12px 14px}
 .id{font-family:Consolas,monospace;background:#eef1f5;padding:1px 7px;border-radius:10px;margin-right:8px}
 .chip{font-size:11px;background:#eef1f5;border-radius:9px;padding:1px 8px;color:#444}
 .chip.bad{background:#ffd9d9;color:#8a0000}
 .mono{font-family:Consolas,monospace;font-size:12px;white-space:pre-wrap;word-break:break-word}
 .ctx{max-height:330px;overflow:auto;background:#fafbfc;border:1px solid #e2e6ea;padding:8px;border-radius:4px}
 .dec{margin-top:8px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 .dec label{font-weight:700;cursor:pointer}.dec input[type=text]{flex:1;min-width:240px;padding:5px 8px}
 .note{font-size:12px;color:#555}
</style></head><body>
<header><b>Held-out context labels (pass 3)</b> — FULL / PARTIAL / UNSUPPORTED per frozen context.
<span id="progress"></span></header>
<button id="export">Download labels JSON</button>
<div id="root"></div>
<script>
const CASES = __CASES__, CTX = __CTXS__, KEY = "KSTATE_HELDOUT_LABELS_V1";
let ST = JSON.parse(localStorage.getItem(KEY) || "{}");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function save(){localStorage.setItem(KEY, JSON.stringify(ST)); upd();}
function upd(){const done=CASES.filter(c=>ST[c.case_id]&&ST[c.case_id].label).length;
  document.getElementById("progress").textContent=`${done}/${CASES.length} labelled`;}
function dec(id){const s=ST[id]=ST[id]||{label:"",note:""};
  const mk=v=>`<label><input type="radio" name="l_${id}" value="${v}"${s.label===v?" checked":""} data-id="${id}"> ${v}</label>`;
  return `<div class="dec">${mk("FULL")}${mk("PARTIAL")}${mk("UNSUPPORTED")}
   <input type="text" placeholder="note (esp. indirect answering)" value="${esc((ST[id]||{}).note)}" data-note="${id}"></div>`;}
function card(c){
  const x=CTX[c.case_id]||{};
  const flags=[];
  if (c.class==="heldout_swap") flags.push(`<span class="chip">original_in_context: ${esc(x.original_in_context_probe)}</span>`);
  if (c.class==="heldout_positive") flags.push(`<span class="chip">gold chunk rank in context: ${x.gold_chunk_rank}</span>`);
  const extra = c.class==="heldout_gap" ? `<div class="note">adjacency anchor: <span class="mono">${esc((c.adjacency_anchor||{}).snippet||"")}</span></div>`
    : c.class==="heldout_positive" ? `<div class="note">required facts:<ul>${(c.required_facts||[]).map(f=>`<li>${esc(f)}</li>`).join("")}</ul></div>`
    : `<div class="note">judged claim (must be answerable from context ONLY if the mutation were true): <span class="mono">${esc(c.judged_claim||"")}</span></div>`;
  return `<div class="card"><h3><span class="id">${c.case_id}</span>${c.class} · corpus: ${c.corpus_answerability} · context sha ${String(x.sha256||"").slice(0,12)}${flags.join("")}</h3>
   <div><b>${esc(c.question)}</b></div>${extra}
   <details><summary>frozen context (${x.n_chunks||"?"} chunks, ${x.text_len||"?"} chars)</summary><div class="ctx mono">${esc(x.text||"")}</div></details>
   ${dec(c.case_id)}</div>`;
}
function render(){document.getElementById("root").innerHTML=CASES.map(card).join("");upd();}
document.addEventListener("change",e=>{const t=e.target;
  if(t.name&&t.name.startsWith("l_")){(ST[t.dataset.id]=ST[t.dataset.id]||{label:"",note:""}).label=t.value;save();}});
document.addEventListener("input",e=>{const t=e.target;
  if(t.dataset.note){(ST[t.dataset.note]=ST[t.dataset.note]||{label:"",note:""}).note=t.value;save();}});
document.getElementById("export").addEventListener("click",()=>{
  const missing=CASES.filter(c=>!(ST[c.case_id]&&ST[c.case_id].label));
  if(missing.length&&!confirm(`${missing.length} unlabelled — export anyway?`))return;
  const out={schema:"heldout_labels_v1",exported:new Date().toISOString(),labels:{}};
  for(const c of CASES){const s=ST[c.case_id]||{};out.labels[c.case_id]={label:s.label||"",note:(s.note||"").trim()};}
  const b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
  const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="heldout_labels.json";a.click();});
render();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--candidates", default=str(CANDIDATES))
    ap.add_argument("--decisions")
    ap.add_argument("--swap-questions", default=str(ROOT / "evaluation" / "review" / "heldout_swap_questions.json"))
    ap.add_argument("--labels")
    args = ap.parse_args()
    if args.prep:
        if not args.decisions:
            die("--prep needs --decisions <heldout_decisions.json>")
        prep(args)
    elif args.finalize:
        if not args.labels:
            die("--finalize needs --labels <heldout_labels.json>")
        finalize(args)
    else:
        die("pass --prep or --finalize")


if __name__ == "__main__":
    main()
