# Claim-level GPT-OSS vs Jev on books_v2 (43 answerable, real noisy retrieval) — D-044

- **Date**: 2026-09-18
- **Pipeline**: `evaluation/suite/books_claim_benchmark.py`
- **GPT-OSS arm**: `claim_evaluator.evaluate_claims` @ `groq:openai/gpt-oss-120b` (D-042 pipeline)
- **Jev arm**: `jev_adapter.build_claim_questions`->`derive_claim_status` @ TypeSafe direct `jev-latest` (`jev-1.13.0`), P1 unanimity, plus holistic tripwire
- **Evidence**: top-10 hybrid-RRF chunks from the production 6,721-chunk pymupdf_md index (real noisy retrieval)
- **Labels**: books_v2 `required_facts` + `gold_chunk_ids` (41/43 matched; g004/g076 unmatched)
- **Conditions**: frozen per D-041/D-042 (all 43 answerable `books_v2` cases included; the 7 unanswerable cases excluded by design, cache off, fail-closed on API error, no production changes)

## 1. Headline outcomes

| arm | CORRECT | AMBIGUOUS | INCORRECT | UNSUPPORTED | ERROR |
|---|---|---|---|---|---|
| GPT-OSS claim pipeline | 17 | 26 | 0 | 0 | 0 |
| Jev P1 (claim unanimity) | 34 | 5 | 0 | 4 | 0 |
| Jev holistic | 35 | 8 | 0 | 0 | 0 |

- Gold chunk in top-10: **32/43 (74.4%)**
- GPT-OSS cases with all claims quote-verified SUPPORTED: **17/43 (39.5%)**
- GPT-OSS CORRECT while gold absent (tripwire proxy): **2** (g004, g070)
- Jev P1 CORRECT while gold absent: **6** (g004, g006, g058, g059, g065, g070)

> **Verdict**: all 43 answerable cases expect CORRECT. GPT-OSS reaches quote-verified SUPPORTED on 39.5% only — the D-042 cutover gate (>=40/43) is **NOT met** on real noisy retrieval.

## 2. Per-claim cross-tab (claims = 108)

| GPT-OSS \ Jev | SUPPORTED | PARTIAL | MISSING | CONTRADICTED |
|---|---|---|---|---|
| SUPPORTED | 61 | 1 | 1 | 0 |
| PARTIAL | 28 | 1 | 0 | 0 |
| MISSING | 4 | 1 | 11 | 0 |
| CONTRADICTED | 0 | 0 | 0 | 0 |

- Binary (SUPPORTED-vs-not) agreement: **74/108** (68.5%)
- Dominant disagreement: **GPT-OSS PARTIAL (quote-guard downgrade) x Jev SUPPORTED = 28 claims** — Jev certifies despite no verifiable verbatim quote.
- Close agreement on refusal: GPT-OSS MISSING x Jev MISSING = 11 (both refuse on genuinely absent evidence).

## 3. Jev noul calibration on real retrieval

| noul | mean | min | max |
|---|---|---|---|
| supported | 0.825 | 0.05 | 0.99 |
| sufficient | 0.764 | 0.05 | 0.98 |
| contradicted | 0.065 | 0.02 | 0.23 |

- Clean separation (supported mean 0.825 vs contradicted mean 0.065): Jev's per-claim signal is well-calibrated *as a probability*, even where GPT-OSS quote-containment refuses.

## 4. By category

| category | n | gold top-10 | GPT-OSS CORRECT | Jev P1 CORRECT |
|---|---|---|---|---|
| direct_retrieval | 16 | 14 | 11 | 16 |
| conceptual_synthesis | 8 | 8 | 2 | 8 |
| retrieval_discrimination | 8 | 5 | 4 | 6 |
| multi_hop | 6 | 4 | 0 | 1 |
| cross_document | 5 | 1 | 0 | 3 |

- Jev P1 rescues all 16 direct_retrieval; GPT-OSS certifies 11. Both collapse on multi_hop (Jev 1/6, GPT-OSS 0/6).
- GPT-OSS quote guard certifies ZERO of the 6 multi_hop and 5 cross_document cases — the verbatim-quote requirement is systematically unsatisfiable across hops/sources.

## 5. Per-case verdict matrix

| cid | category | gold | gptoss | jevP1 | jevhol | jev claims (su/sf) |
|---|---|---|---|---|---|---|
| g001 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.97) |
| g002 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.99),S(0.98) |
| g003 | direct_retrieval | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.98),S(0.87) |
| g004 | direct_retrieval | N | CORRECT | CORRECT | CORRECT | S(0.94) |
| g005 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.97) |
| g006 | direct_retrieval | N | AMBIGUOUS | CORRECT | CORRECT | S(0.96) |
| g007 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.98),S(0.98) |
| g008 | direct_retrieval | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.99),S(0.98) |
| g009 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.96),S(0.91) |
| g010 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.98),S(0.98) |
| g011 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.99),S(0.98) |
| g012 | direct_retrieval | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.97),S(0.96) |
| g013 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.95),S(0.95) |
| g014 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.99),S(0.99) |
| g015 | direct_retrieval | Y | CORRECT | CORRECT | CORRECT | S(0.94),S(0.94),S(0.94) |
| g016 | direct_retrieval | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.97),S(0.71) |
| g049 | conceptual_synthesis | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.98),S(0.93),S(0.98),S(0.97) |
| g050 | conceptual_synthesis | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.87),S(0.92),S(0.97) |
| g051 | conceptual_synthesis | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.98),S(0.97),S(0.97) |
| g052 | conceptual_synthesis | Y | AMBIGUOUS | CORRECT | AMBIGUOUS | S(0.43),S(0.97),S(0.93),S(0.51) |
| g053 | conceptual_synthesis | Y | CORRECT | CORRECT | CORRECT | S(0.98),S(0.97),S(0.94) |
| g054 | conceptual_synthesis | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.99),S(0.94),S(0.81) |
| g055 | conceptual_synthesis | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.97),S(0.97) |
| g056 | conceptual_synthesis | Y | CORRECT | CORRECT | CORRECT | S(0.98),S(0.97),S(0.95) |
| g057 | cross_document | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.98),S(0.97),S(0.85) |
| g058 | cross_document | N | AMBIGUOUS | CORRECT | CORRECT | S(0.95),S(0.86),S(0.96) |
| g059 | cross_document | N | AMBIGUOUS | CORRECT | CORRECT | S(0.85),S(0.94) |
| g060 | cross_document | N | AMBIGUOUS | UNSUPPORTED | AMBIGUOUS | M(0.18),M(0.12),S(0.85) |
| g062 | cross_document | N | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | M(0.34),P(0.93),P(0.54) |
| g063 | retrieval_discrimination | N | AMBIGUOUS | UNSUPPORTED | AMBIGUOUS | S(0.87),M(0.07),M(0.45) |
| g064 | retrieval_discrimination | Y | CORRECT | CORRECT | CORRECT | S(0.98),S(0.98) |
| g065 | retrieval_discrimination | N | AMBIGUOUS | CORRECT | CORRECT | S(0.56),S(0.97),S(0.64) |
| g066 | retrieval_discrimination | Y | CORRECT | CORRECT | CORRECT | S(0.99),S(0.94),S(0.93) |
| g067 | retrieval_discrimination | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.88),S(0.86),S(0.97) |
| g068 | retrieval_discrimination | Y | CORRECT | CORRECT | CORRECT | S(0.98),S(0.96),S(0.97) |
| g069 | retrieval_discrimination | Y | AMBIGUOUS | AMBIGUOUS | CORRECT | S(0.97),S(0.96),M(0.13) |
| g070 | retrieval_discrimination | N | CORRECT | CORRECT | CORRECT | S(0.97),S(0.86) |
| g071 | multi_hop | Y | AMBIGUOUS | UNSUPPORTED | AMBIGUOUS | M(0.15),M(0.08),S(0.86) |
| g072 | multi_hop | N | AMBIGUOUS | AMBIGUOUS | CORRECT | M(0.14),S(0.78),S(0.73) |
| g073 | multi_hop | Y | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | S(0.88),S(0.97),P(0.44) |
| g074 | multi_hop | Y | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | S(0.92),S(0.97),M(0.05) |
| g075 | multi_hop | Y | AMBIGUOUS | CORRECT | CORRECT | S(0.97),S(0.68),S(0.70) |
| g076 | multi_hop | N | AMBIGUOUS | UNSUPPORTED | AMBIGUOUS | S(0.87),M(0.07),M(0.07) |

---
Generated from the JSON artifact produced by `evaluation/suite/books_claim_benchmark.py`; the historical `_report_d044.py` helper is not present in the current tree.
