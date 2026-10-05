"""Domain/scope gate bake-off: 4o-mini (shipping) vs Jev vs deterministic.

WHY THIS EXISTS. `check_domain_scope` runs on 4o-mini and decides scope with a
3-way prompt. It has never been measured: books_v2 is 44 answerable + 6
unanswerable and every one is in-domain, so there was no negative class. Worse,
its failure path is dishonest - a transient API error returns
`domain="OUT_OF_SCOPE", domain_confidence=1.0`, which the user sees as a scope
refusal. That was observed live on g073.

Three candidates, one scorecard:

  A. 4o-mini prompt (current production behaviour), Stage.INTENT
  B. Jev `typesafe/jev-1.13` - a non-generative decision model, one `choice`
     question over {AI_THEORY, AI_INFRASTRUCTURE, OUT_OF_SCOPE}. Chosen because
     scope is a closed rubric and routing is its documented strength, and because
     it returns a calibrated per-class distribution instead of a self-reported
     confidence. Research finding that drives the design: at the DEFAULT 0.5
     cutoff Jev scored 7 points WORSE than Claude Opus 5; tuned to 0.80 it tied
     (Arize, 23,325 judgments). So the threshold is swept, not assumed.
  C. Deterministic - max cosine similarity of the query embedding against a
     sample of corpus chunks. No model, no API, no network, reproducible. Included
     because the corpus is 3 fixed textbooks, so "is this in scope" may be
     answerable from the index alone.

PRE-REGISTERED, BEFORE ANY RESULT IS SEEN. Non-negotiable here, because the
project has already been fooled once by a bar chosen after looking at data
(7a9ec15 used a +0.05 similarity threshold over 13 anchors and "refuted" header
dilution on it).

  PRIMARY METRIC: balanced accuracy at the operating point, then false-accept
  rate on out-of-domain. False-accept is the dangerous direction: a gate that
  lets a non-ML question through reaches the WEB FALLBACK and the web will
  answer it. False-reject only wastes a request.

  WHY BALANCED ACCURACY AND NOT RAW ACCURACY: the set is deliberately lopsided
  (11 in-domain, 17 out-of-domain, 8 of the outs adversarial). Raw accuracy pays
  a classifier for the majority class, so a degenerate "always refuse" scores
  61% here. Arize documented exactly this: raw and balanced accuracy peak at
  different cutoffs.

  CANDIDATE WINS if ALL hold:
    1. balanced accuracy >= 0.90
    2. false-accept rate on out-of-domain <= 0.10
    3. beats the 4o-mini baseline's balanced accuracy
  TIE      if within 0.02 of the best balanced accuracy
  LOSS     otherwise
  FAIL     if a candidate cannot be evaluated at all

  For the deterministic arm the threshold is swept and the BEST point is reported,
  which is generous to it by construction. Same generosity for Jev (threshold
  swept on the same data). Note the resulting optimism: thresholds are tuned on
  the same points they are scored on, so every number here is an UPPER BOUND.
  With 27 points one case is 3.7%, so the 0.02 tie band is under half a case and
  should be read as "indistinguishable", not as a real difference.

  The `hard` flag marks adversarial cases (ML vocabulary in a non-ML context). They
  are reported separately because that is where a lexical/corpus-similarity gate
  should be expected to fail: 'neural network route handler' is lexically close to
  the corpus while being out of scope. If the deterministic arm ties overall but
  collapses on `hard`, that is the finding, and it is reported as such rather
  than averaged away.

COST: Jev only, ~28 requests x ~400 input tokens = ~$0.0005. 4o-mini needs the
aicredits key, which is currently HALTED, so arm A is reported as
"not evaluated (no key)" unless KSTATE_ALLOW_AICREDITS=1 is set. That is
intentional: do not spend against a key the owner has paused.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "domain_probe_set.json"

DOMAIN_CLASSES = ["AI_THEORY", "AI_INFRASTRUCTURE", "OUT_OF_SCOPE"]

# Criteria text. Jev "reads criteria literally" (OpenRouter), so this is written
# as a spec rather than prose, and each class is described by what it DOES
# rather than by example topics - examples pull it toward the training corpus.
JEV_CRITERIA = {
    "AI_THEORY": (
        "The question asks about machine-learning or data-science CONCEPTS, "
        "METHODS, MATHEMATICS or RESULTS: learning theory, optimisation, "
        "generalisation, probability, linear algebra, model architectures, "
        "losses, regularisation, inference, or the findings of a named researcher."
    ),
    "AI_INFRASTRUCTURE": (
        "The question asks about the ENGINEERING and SYSTEMS needed to build or "
        "run machine-learning systems: frameworks, libraries, hardware and "
        "accelerators, deployment, distributed training, data pipelines, MLOps, "
        "or ML-specific tooling. The ML system must be the subject."
    ),
    "OUT_OF_SCOPE": (
        "The question is NOT about machine learning or data science, even if it "
        "uses words like 'model', 'neural network', 'training', 'transformer', "
        "'gradient', 'cluster' or 'bias' in a non-ML sense. Includes: general "
        "software engineering, web frameworks, databases, DevOps, business, "
        "health, medicine, law, finance, cooking, sport, travel, creative writing, "
        "and personal advice."
    ),
}

MIN_BALANCED_ACC = 0.90
MAX_FALSE_ACCEPT = 0.10
TIE_BAND = 0.02


# ------------------------------------------------------------------ metrics

def confusion(preds: dict[str, str], cases: list[dict]) -> dict:
    """preds: case_id -> predicted domain. Binary view: 'in' vs 'out'.

    FN (dangerous) = an out-of-domain case predicted in-domain, because it reaches
    retrieval and then the web fallback.
    FP (wasteful)  = an in-domain case predicted out-of-domain.
    """
    tp = fp = fn = tn = 0
    wrong = []
    for c in cases:
        p = preds.get(c["id"])
        if p is None:
            continue
        pred_in = p != "OUT_OF_SCOPE"
        true_in = c["label"] == "in"
        if pred_in and true_in:
            tp += 1
        elif pred_in and not true_in:
            fn += 1
            wrong.append({"id": c["id"], "q": c["q"], "pred": p, "true": "out", "hard": c["hard"]})
        elif not pred_in and true_in:
            fp += 1
            wrong.append({"id": c["id"], "q": c["q"], "pred": p, "true": "in", "hard": c["hard"]})
        else:
            tn += 1
    n_in, n_out = tp + fp, fn + tn
    tnr = tn / n_out if n_out else None      # correctly refused out-of-domain
    tpr = tp / n_in if n_in else None         # correctly admitted in-domain
    bal = (tnr + tpr) / 2 if (tnr is not None and tpr is not None) else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_in": n_in, "n_out": n_out,
        "true_accept_rate_in_domain": tpr,
        "true_refusal_rate_out_of_domain": tnr,
        "false_accept_rate_out_of_domain": (1 - tnr) if tnr is not None else None,
        "false_reject_rate_in_domain": (1 - tpr) if tpr is not None else None,
        "balanced_accuracy": bal,
        "raw_accuracy": ((tp + tn) / (tp + fp + fn + tn)) if (tp + fp + fn + tn) else None,
        "note": "FN (out-of-domain admitted) is the dangerous direction: it reaches "
                "the web fallback, which will answer the question.",
        "errors": wrong,
    }


def hard_breakdown(preds: dict[str, str], cases: list[dict]) -> dict:
    out = {}
    for flag in (False, True):
        sub = [c for c in cases if c["hard"] == flag]
        if not sub:
            continue
        m = confusion(preds, sub)
        out["hard" if flag else "easy"] = {
            "n": len(sub),
            "balanced_accuracy": m["balanced_accuracy"],
            "false_accept_rate": m["false_accept_rate_out_of_domain"],
            "confusion": {k: m[k] for k in ("tp", "fp", "fn", "tn")},
        }
    return out


# ------------------------------------------------------------------ arm C

def deterministic_arm(cases: list[dict], sample: int = 1500, seed: int = 0) -> dict:
    """Max cosine similarity between the query and a sample of corpus chunks.

    No model call, no API, no network. `threshold` on that similarity is the only
    free parameter, swept below. Uses the same bge-small-en-v1.5 embeddings the
    retriever uses, so it costs nothing extra to evaluate.
    """
    import random

    import numpy as np
    from graph import all_chunks, embeddings

    rng = random.Random(seed)
    idx = rng.sample(range(len(all_chunks)), min(sample, len(all_chunks)))
    corpus = np.asarray(embeddings.embed_documents([all_chunks[i].page_content for i in idx]),
                        dtype=np.float32)
    # embeddings are normalised at construction, but re-normalise defensively so
    # the similarity is a true cosine regardless of encoder settings.
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True).clip(min=1e-9)

    out = {}
    for c in cases:
        q = np.asarray(embeddings.embed_query(c["q"]), dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-9)
        sims = corpus @ q
        top = np.sort(sims)[::-1][:25]
        out[c["id"]] = {
            "max_cos": float(sims.max()),
            "top25_mean": float(top.mean()),
            "top5_mean": float(top[:5].mean()),
        }
    return out


def sweep_deterministic(sims: dict, cases: list[dict], key: str) -> list[dict]:
    """Threshold sweep. Every threshold produces binary preds; score each."""
    rows = []
    for thr in [round(x, 4) for x in
                [0.30 + 0.005 * i for i in range(0, 61)]]:
        preds = {cid: ("AI_THEORY" if v[key] >= thr else "OUT_OF_SCOPE")
                 for cid, v in sims.items()}
        m = confusion(preds, cases)
        rows.append({"threshold": thr, "signal": key,
                     "balanced_accuracy": m["balanced_accuracy"],
                     "false_accept_rate_out_of_domain": m["false_accept_rate_out_of_domain"],
                     "true_refusal_rate_out_of_domain": m["true_refusal_rate_out_of_domain"],
                     "true_accept_rate_in_domain": m["true_accept_rate_in_domain"],
                     "confusion": {k: m[k] for k in ("tp", "fp", "fn", "tn")}})
    return rows


# ------------------------------------------------------------------ arm B

def jev_arm(cases: list[dict], model: str = "jev-1.13.0") -> tuple[dict, dict]:
    """One Jev request per question: a single `choice` over the three classes.

    MODEL ID: `jev-1.13.0`, NOT `typesafe/jev-1.13`. The adapter posts to the
    direct TypeSafe endpoint `api.typesafe.ai/v1/systemone`, which rejects the
    OpenRouter-namespaced id with HTTP 400. Verified both: `typesafe/jev-1.13`
    -> 400, `jev-1.13.0` and `jev-latest` -> 200. This is the same
    version-pinning the atomic judge already uses, so the two agree.

    Uses `JevClient.call(state=..., questions=...)` and reads `.response_json` -
    the adapter's real surface. An earlier version of this script called a
    non-existent `client.evaluate()`, every request raised AttributeError, and the
    scorer below happily turned 100% API failure into a balanced accuracy of 0.500
    (the degenerate always-refuse score). That is exactly the vacuous-pass failure
    this project has already hit twice, so `sweep_jev` now refuses to score an arm
    with missing answers instead of defaulting them.

    The threshold sweep lives in `sweep_jev` because the decision must be taken on
    P(OUT_OF_SCOPE) from the returned distribution, NOT on Jev's `confidence`
    field - TypeSafe derives confidence from distribution SHARPNESS, not
    correctness, so a wrong answer can carry confidence 1.0.
    """
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
    from jev_adapter import JevClient  # type: ignore

    client = JevClient(model=model)
    raw = {}
    # SUM usage across requests. An earlier version overwrote `usage` on every
    # iteration, so the reported cost was the LAST call's 553 tokens, not the
    # total - which understated spend by the number of cases and made the cost
    # line meaningless as a budget signal.
    usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
    for c in cases:
        try:
            res = client.call(
                state=json.dumps({"question": c["q"]}),
                questions={"scope": {"type": "choice",
                                     "instructions": "Classify the scope of the question.",
                                     "criteria": JEV_CRITERIA}},
            )
        except Exception as exc:  # noqa: BLE001
            raw[c["id"]] = {"error": "%s: %s" % (type(exc).__name__, exc)}
            continue
        if res.api_failure:
            raw[c["id"]] = {"error": res.api_failure,
                            "meta": res.meta.to_dict() if hasattr(res.meta, "to_dict") else None}
            continue
        ans = ((res.response_json or {}).get("answers") or {}).get("scope") or {}
        raw[c["id"]] = {
            "choice": ans.get("choice"),
            "confidence": ans.get("confidence"),
            "probabilities": ans.get("probabilities") or {},
            "model": (res.response_json or {}).get("model"),
        }
        u = (res.response_json or {}).get("usage") or {}
        usage["input_tokens"] += int(u.get("input_tokens") or 0)
        usage["output_tokens"] += int(u.get("output_tokens") or 0)
        usage["requests"] += 1
    usage["estimated_cost_usd"] = round(usage["input_tokens"] / 1e6 * 0.042, 8)
    return raw, usage


def sweep_jev(raw: dict, cases: list[dict]) -> tuple[list[dict] | None, str]:
    """Sweep P(OUT_OF_SCOPE) -> refuse. The calibrated dial the research says to use.

    Returns (rows, note). `rows` is None when any case is missing an answer, which
    makes the arm INVALID rather than silently scored as always-refuse.
    """
    missing = [c["id"] for c in cases
               if not (raw.get(c["id"]) or {}).get("probabilities")]
    if missing:
        sample = None
        for cid in missing:
            e = (raw.get(cid) or {}).get("error")
            if e and sample is None:
                sample = "%s: %s" % (cid, e)
        return None, ("INVALID: %d/%d case(s) returned no probabilities%s. Refusing to "
                      "score - a missing answer defaulting to P(OUT_OF_SCOPE)=1.0 scores "
                      "exactly like the degenerate always-refuse classifier."
                      % (len(missing), len(cases), ("; first error -> %s" % sample) if sample else ""))
    rows = []
    # Grid runs 0.01 -> 0.99, NOT 0.05 -> 0.95. The first sweep's optimum landed
    # exactly on the old floor (0.05), which means the true optimum was outside the
    # grid and the reported best point was an artefact of where the sweep stopped.
    # Jev wants to refuse aggressively on this task, so the interesting region is
    # the low end.
    for thr in [round(0.01 * i, 2) for i in range(1, 100)]:
        preds = {}
        for c in cases:
            p_out = float(raw[c["id"]]["probabilities"].get("OUT_OF_SCOPE", 0.0))
            preds[c["id"]] = "OUT_OF_SCOPE" if p_out >= thr else "AI_THEORY"
        m = confusion(preds, cases)
        rows.append({"threshold": thr,
                     "balanced_accuracy": m["balanced_accuracy"],
                     "false_accept_rate_out_of_domain": m["false_accept_rate_out_of_domain"],
                     "true_refusal_rate_out_of_domain": m["true_refusal_rate_out_of_domain"],
                     "true_accept_rate_in_domain": m["true_accept_rate_in_domain"],
                     "confusion": {k: m[k] for k in ("tp", "fp", "fn", "tn")}})
    return rows, "scored %d cases" % len(cases)


# ------------------------------------------------------------------ arm A

def four_o_mini_arm(cases: list[dict]) -> tuple[dict | None, str]:
    """Current production behaviour. Skipped unless explicitly re-enabled."""
    if os.getenv("KSTATE_ALLOW_AICREDITS", "0") != "1":
        return None, "not evaluated: aicredits key is halted by owner decision (2026-10-04)"
    try:
        from graph import domain_prompt  # noqa: F401
        from model_router import ModelRouter
        from models import DomainClassification
        router = ModelRouter()
    except Exception as exc:  # noqa: BLE001
        return None, "unavailable: %s: %s" % (type(exc).__name__, exc)
    raise SystemExit("4o-mini path needs an async runner; see run_four_o_mini_async()")


# ------------------------------------------------------------------ report

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="domain_gate_bakeoff_2026-10-04.json")
    ap.add_argument("--skip-jev", action="store_true")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    data = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = data["cases"]
    n_in = sum(1 for c in cases if c["label"] == "in")
    n_out = sum(1 for c in cases if c["label"] == "out")
    n_hard = sum(1 for c in cases if c["hard"])

    print("=" * 78)
    print("DOMAIN GATE BAKEOFF - pre-registered rules, nothing tuned after the fact")
    print("=" * 78)
    print("  cases=%d  in=%d  out=%d  hard=%d" % (len(cases), n_in, n_out, n_hard))
    print("  degenerate 'always refuse' balanced accuracy = %.4f" % (0.5 * n_in / len(cases) + 0.5))
    print("  degenerate 'always admit'  balanced accuracy = %.4f" % (0.5 + 0.5 * n_out / len(cases)))
    print()
    print("  RULES  WIN iff balanced_acc >= %.2f AND false_accept <= %.2f AND beats 4o-mini"
          % (MIN_BALANCED_ACC, MAX_FALSE_ACCEPT))
    print("  UPPER BOUND WARNING: thresholds are swept on the same points they are")
    print("  scored on, so every figure below is optimistic.")
    print()

    results = {"n_cases": len(cases), "n_in": n_in, "n_out": n_out, "n_hard": n_hard,
               "pre_registered": {
                   "min_balanced_accuracy": MIN_BALANCED_ACC,
                   "max_false_accept_rate": MAX_FALSE_ACCEPT,
                   "tie_band": TIE_BAND,
                   "caveat": "thresholds swept on the evaluation set -> upper bound",
               },
               "cases": cases, "arms": {}}

    # ---- arm C: deterministic
    print("-" * 78)
    print("ARM C - deterministic corpus cosine (local, no API)")
    print("-" * 78)
    det = deterministic_arm(cases)
    results["arms"]["deterministic"] = {"signals": det, "sweeps": {}}
    best = None
    for key in ("max_cos", "top25_mean", "top5_mean"):
        rows = sweep_deterministic(det, cases, key)
        results["arms"]["deterministic"]["sweeps"][key] = rows
        b = max(rows, key=lambda r: (r["balanced_accuracy"] or 0))
        if best is None or (b["balanced_accuracy"] or 0) > (best[1]["balanced_accuracy"] or 0):
            best = (key, b)
    key, b = best
    print("  best signal=%s at threshold %.4f" % (key, b["threshold"]))
    print("    balanced accuracy : %.4f" % b["balanced_accuracy"])
    print("    false accept (out): %.4f" % b["false_accept_rate_out_of_domain"])
    print("    true accept  (in) : %.4f" % b["true_accept_rate_in_domain"])
    print("    TP/FP/FN/TN       : %s" % b["confusion"])
    det_preds = {cid: ("AI_THEORY" if v[key] >= b["threshold"] else "OUT_OF_SCOPE")
                 for cid, v in det.items()}
    hb = hard_breakdown(det_preds, cases)
    for name, v in hb.items():
        print("    %-5s (n=%2d) balanced=%.4f  false_accept=%.4f"
              % (name, v["n"], v["balanced_accuracy"], v["false_accept_rate"]))
    results["arms"]["deterministic"]["best"] = {"signal": key, **{k: v for k, v in b.items() if k != "confusion"}}
    results["arms"]["deterministic"]["hard_breakdown"] = hb
    results["arms"]["deterministic"]["errors"] = confusion(det_preds, cases)["errors"]
    print()

    # ---- arm B: Jev
    if not args.skip_jev:
        print("-" * 78)
        print("ARM B - Jev choice (jev-1.13.0)")
        print("-" * 78)
        try:
            raw, usage = jev_arm(cases)
            rows, note = sweep_jev(raw, cases)
            results["arms"]["jev"] = {"raw": raw, "usage": usage, "sweep_note": note}
            if rows is None:
                print("  %s" % note)
                print("  ARM INVALID - not scored.")
                results["arms"]["jev"]["invalid"] = note
                raise StopIteration
            results["arms"]["jev"]["sweeps"] = rows
            b = max(rows, key=lambda r: (r["balanced_accuracy"] or 0))
            results["arms"]["jev"]["best"] = {k: v for k, v in b.items() if k != "confusion"}
            print("  usage: %s" % json.dumps(usage))
            print("  best threshold P(OUT_OF_SCOPE) >= %.2f" % b["threshold"])
            print("    balanced accuracy : %.4f" % b["balanced_accuracy"])
            print("    false accept (out): %.4f" % b["false_accept_rate_out_of_domain"])
            print("    true accept  (in) : %.4f" % b["true_accept_rate_in_domain"])
            print("    TP/FP/FN/TN       : %s" % b["confusion"])
            safe = min(rows, key=lambda r: (r["false_accept_rate_out_of_domain"] or 1))
            print("    conservative point (min false-accept): thr=%.2f bal=%.4f fa=%.4f"
                  % (safe["threshold"], safe["balanced_accuracy"] or 0,
                     safe["false_accept_rate_out_of_domain"] or 0))
            jev_preds = {}
            for c in cases:
                p_out = float(raw[c["id"]]["probabilities"].get("OUT_OF_SCOPE", 0.0))
                jev_preds[c["id"]] = "OUT_OF_SCOPE" if p_out >= b["threshold"] else "AI_THEORY"
            hb = hard_breakdown(jev_preds, cases)
            for name, v in hb.items():
                print("    %-5s (n=%2d) balanced=%.4f  false_accept=%.4f"
                      % (name, v["n"], v["balanced_accuracy"], v["false_accept_rate"]))
            results["arms"]["jev"]["hard_breakdown"] = hb
            results["arms"]["jev"]["errors"] = confusion(jev_preds, cases)["errors"]
        except StopIteration:
            pass
        except Exception as exc:  # noqa: BLE001
            print("  FAILED: %s: %s" % (type(exc).__name__, exc))
            results["arms"]["jev"] = {"failed": "%s: %s" % (type(exc).__name__, exc)}
        print()

    # ---- arm A: 4o-mini
    print("-" * 78)
    print("ARM A - 4o-mini prompt (current production)")
    print("-" * 78)
    arm_a, why = four_o_mini_arm(cases)
    print("  %s" % why)
    results["arms"]["four_o_mini"] = {"evaluated": arm_a is not None, "reason": why}
    print()

    # ---- verdict
    print("=" * 78)
    print("SCORECARD")
    print("=" * 78)
    print("  %-16s %10s %10s %8s" % ("arm", "bal_acc", "false_acc", "verdict"))
    ranked = []
    for name in ("deterministic", "jev", "four_o_mini"):
        arm = results["arms"].get(name) or {}
        if arm.get("failed") or not arm.get("best"):
            print("  %-16s %10s %10s %8s" % (name, "-", "-", "NOT EVAL"))
            continue
        ba = arm["best"]["balanced_accuracy"] or 0
        fa = arm["best"]["false_accept_rate_out_of_domain"] or 0
        ok = ba >= MIN_BALANCED_ACC and fa <= MAX_FALSE_ACCEPT
        ranked.append((ba, fa, name))
        print("  %-16s %10.4f %10.4f %8s" % (name, ba, fa, "MEETS BAR" if ok else "below bar"))

    if ranked:
        ranked.sort(reverse=True)
        top_ba = ranked[0][0]
        print()
        print("  best: %s (balanced accuracy %.4f)" % (ranked[0][2], top_ba))
        for ba, fa, name in ranked:
            if abs(ba - top_ba) <= TIE_BAND and name != ranked[0][2]:
                print("  TIE with %s (delta %.4f <= %.2f band - indistinguishable at n=%d)"
                      % (name, top_ba - ba, TIE_BAND, len(cases)))
    print()
    print("  Decision rule: 4o-mini could not be scored, so 'beats 4o-mini' cannot be")
    print("  evaluated and no arm can be declared WINNER on rule 3. Reported as a")
    print("  bake-off table, not a verdict.")

    (RESULTS / args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())