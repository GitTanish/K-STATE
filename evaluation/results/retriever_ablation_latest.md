# Retriever-Leg Ablation - dense vs BM25 vs RRF (books_v1, calibrated)

Scorable questions: 22 | k=10 | zero LLM calls
Run: 2026-08-26T05:32:54.374236+00:00

## Leaderboard

| metric | dense only | sparse (BM25) | RRF fused |
|---|---:|---:|---:|
| **MRR@10** | 0.917 | 0.955 | 0.924 |
| recall@1 | 0.864 | 0.909 | 0.864 |
| recall@3 | 0.955 | 1.000 | 1.000 |
| recall@5 | 0.955 | 1.000 | 1.000 |
| recall@8 | 1.000 | 1.000 | 1.000 |
| recall@10 | 1.000 | 1.000 | 1.000 |
| precision@5 | 0.809 | 0.809 | 0.818 |
| strong-evidence hit | 0.818 | 0.682 | 0.773 |

## MRR by query archetype

| archetype | n | dense | sparse | fused |
|---|---:|---:|---:|---:|
| comparative | 3 | 1.000 | 1.000 | 1.000 |
| concept_paraphrase | 2 | 1.000 | 1.000 | 1.000 |
| exact_term | 7 | 0.881 | 0.929 | 0.929 |
| numeric_formula | 5 | 0.900 | 1.000 | 1.000 |
| procedural | 5 | 0.900 | 0.900 | 0.767 |

## Hypothesis verification

| hypothesis | claim | value | verdict |
|---|---|---|---|
| `H1_exact_term_sparse_wins` | MRR(sparse) >= MRR(dense) - 0.02 on exact-term queries | 0.929 vs 0.881 | **PASS** |
| `H2_paraphrase_dense_wins` | MRR(dense) > MRR(sparse) on concept-paraphrase queries | 1.000 vs 1.000 | **FAIL** |
| `H3_fusion_never_loses_recall` | recall@10(fused) >= best single leg - 0.02 | fused 1.000 vs best leg 1.000 | **PASS** |
| `H4_fusion_safe_blend` | MRR(fused) >= worst single leg - 0.01 | fused 0.924 vs worst leg 0.917 | **PASS** |
