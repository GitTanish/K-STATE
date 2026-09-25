# Problem 2 failure investigation — saved artifacts only (2026-09-22)

Source: `evaluation/results/retrieval_only_ablation_2026-09-22.json`
(98 Jev grades, zero generation calls, zero grade errors). Candidate IDs/ranks,
FAISS/BM25/RRF provenance, raw typed Jev answers, coverage, and TR1–TR10 routes
are preserved in that artifact. Gold is offline diagnostic only.

The earlier D-048e generation artifact is explicitly **inconclusive due
infrastructure/provider contamination** and is not used to classify these
failures. This report predates the 2026-09-23 adjudication: g083 is now
answerable and the current dataset has 44 answerable / 6 unanswerable records;
dependent metrics must be rerun.

## Case classifications

| Case | Primary category | Evidence from saved artifacts |
|---|---|---|
| g060 | **5. Facet/global label conflict** | union10 has all 3 facets SUPPORTED and coverage 1.0, but global classification remains INSUFFICIENT; route is TR9b. The conflict is the blocker, not missing evidence. |
| g062 | **1. Evidence absent/incomplete from candidate pool** | Actual excerpts contain the first-order definition (including a direct “only the gradient” passage), but no retrieved passage supplies the required data-per-step/noise relationship. Jev's f1/f2 support is high while sufficiency is low (~0.31–0.47), so PARTIAL is consistent with incomplete evidence; lexical 1.0 on one facet is not full-question support. |
| g063 | **2. Evidence present but ranked below cutoff** | baseline10/corrective10/union10 remain incomplete; baseline20 and union20 reach coverage 1.0 and GENERATE/TR3. The missing facet changes from PARTIAL to SUPPORTED when the candidate pool expands. |
| g069 | **1. Evidence absent/incomplete for the requested distinction** | Gold is retained at rank 1–2, but the saved excerpts show DAE corruption/reconstruction evidence—not an explicit undercomplete-autoencoder distinction. The missing facet has low support/sufficiency (~0.43–0.63 / ~0.26–0.58) until union20 flips it; that transition is evaluator/context-sensitive and may be a false positive, not proof of newly retrieved evidence. |
| g074 | **3. Evidence retrieved but omitted from replacement context** | Baseline gold is rank 4; corrective replacement drops it entirely; union restores it and reaches coverage 1.0/GENERATE. The target facet recovers under replacement, but replacement loses already-supported hop-1 context. |
| g076 | **3. Evidence retrieved but omitted from replacement context** | Corrective10 recovers both target facets but regresses the initially supported encoder-context facet; union10 restores all 3 and reaches GENERATE/TR3. The issue is composition/preservation, not strict sufficiency alone. |
| g077 | **7. Genuine corpus absence** | No gold; all k=10/20/40, corrective, and union arms remain RETRY_LOCAL with no GENERATE. The corpus only contains the 2015 result; the requested post-2017 number is absent. |
| g078 | **7. Genuine corpus absence** | Layer normalization remains absent while batch normalization is supported; all expanded/union arms remain RETRY_LOCAL, never GENERATE. |
| g079 | **7. Genuine corpus absence** | No Transformer/self-attention architecture evidence; all arms remain RETRY_LOCAL, including k=40 and unions. |
| g082 | **7. Genuine corpus absence** | XGBoost/early-stopping evidence is absent; all arms remain RETRY_LOCAL, with contradictions/partial absence signals but no GENERATE. |
| g083 | **7. Genuine corpus absence** | Knowledge distillation is absent; model-compression material is only partial/contradictory; all arms remain RETRY_LOCAL. |

## Raw grade evidence

- **g060 union10:** f0/f1/f2 `supported` nouls `0.96/0.94/0.79`,
  `sufficient` nouls `0.87/0.83/0.62`, all support types DIRECT, but global
  `INSUFFICIENT` probability `0.73` (SUFFICIENT `0.25`). This is a direct
  facet/global disagreement, not a low-confidence facet result.
- **g062:** first-order facet `supported≈0.93` but `sufficient≈0.44–0.47`;
  data/noise facet `supported≈0.79–0.82` but `sufficient≈0.31–0.36`.
  The retrieved first-order definition is real, but the required noise/data
  relationship is not in the saved excerpts.
- **g069:** missing distinction `supported≈0.43–0.63` and
  `sufficient≈0.26–0.58`; union20 is the only arm where it crosses the
  sufficiency threshold. The saved passages show DAE corruption/reconstruction
  material but no explicit undercomplete-AE contrast, so the union20 promotion
  requires independent adjudication.
- **g063:** missing equivariance facet changes from PARTIAL at k=10 to
  SUPPORTED at baseline20/union20, with route TR3/GENERATE.
- **g074/g076:** replacement loses a baseline-supported facet; union restores
  all required facets and reaches TR3/GENERATE.

## Evaluator consistency and citation verification (2026-09-23)

A separate citation-level Jev probe was run on the saved g060/g069 union10 and
union20 contexts, followed by a deterministic candidate-order shuffle. It made
24 Jev calls, 24/24 successful, and zero generation calls.

- **g060:** citations were found for all three required facts in both orders,
  while the saved global output remained `INSUFFICIENT`, `answerable=NO`, and
  `TR9b`. This confirms an evaluator/global-label conflict, not a retrieval
  failure. Source identity changed for two union20 citations under shuffling,
  but citation existence remained stable.
- **g069:** citations were found for the DAE corruption and reconstruction
  facts, but citation-level evaluation returned `NONE` for the required
  undercomplete-autoencoder/no-corruption distinction in both orders. The saved
  union20 result nevertheless became `SUFFICIENT`, `answerable=YES`, and
  `GENERATE`. This is citation-unverified evaluator overacceptance.

The g069 union20 GENERATE must not be counted as a clean retrieval recovery.
The consistency audit recommends an evaluation-only rule requiring a citation
for every required fact before accepting `SUFFICIENT`/`GENERATE`; no production
rule was changed.

See `evaluation/results/evaluator_consistency_report_2026-09-23.md` and the
citation probe artifacts.

## Aggregate findings

- Jev mean coverage / GENERATE: baseline10 `0.393/0`, corrective10 `0.524/2`,
  union10 `0.583/4`, baseline20 `0.464/1`, corrective20 `0.536/3`, union20
  `0.631/6`, facet-union `0.583/4`.
- All union/facet-union non-regression guards passed `14/14`; no selected
  unanswerable case generated.
- Candidate overlap between baseline and corrective queries averaged
  `5.21/10`, `11.14/20`, and `25.43/40` at k=10/20/40.
- Facet-specific queries improved lexical signal in several cases but added no
  route conversions over union10; they are not yet justified as extra calls.
- g060 is an evaluator/global-label bottleneck. g062 is primarily incomplete
  retrieval evidence despite relevant terminology. g063 is candidate depth.
  g074/g076 validate preservation by union. g069 has incomplete explicit
  undercomplete-AE evidence, with a suspicious union20 evaluator promotion.
  g077–g083 preserve fail-closed behavior under all tested compositions.

## Next step

Stop retrieval redesign. Treat g060 and g069 as evaluator-consistency cases:

- g060 needs independent adjudication of the contradictory global label.
- g069 needs the missing undercomplete-autoencoder contrast cited before its
  union20 GENERATE result can be accepted.
- Test the all-facets-cited consistency rule offline against saved raw grades.
- Do not change production routing or retrieve/grade behavior until that audit
  is complete. Keep the GPT-OSS final-answer benchmark gated pending clean
  credentials.
