# Project2 Architecture Comparison

The same 80 business questions and 95 dialogue turns were used for three repeated runs. Scores below use the same v2 rubric and count only complete correctness as P.

| Metric | Full-context baseline | Optimized RAG (`rag_final`) |
|---|---:|---:|
| Three-run average complete correctness | 76.67% | 89.17% |
| Three-run average pass rate (P+W) | 95.00% | 95.83% |
| Average tokens per run | 8.16M | 686.7K |
| Estimated average cost per run | 20.01 CNY | 1.88 CNY |

The optimized RAG improved complete correctness by 12.5 percentage points, a 16.3% relative increase, while reducing estimated model-call cost by 90.6%. Cost is a conservative estimate based on the fixed evaluation rate and is not an account invoice. Repeated runs use the same 80 cases and should be read as stability checks, not 240 independent cases.
