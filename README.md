# CUE-Agent · transaction fraud detection

**The one-shot holdout did not pass all release criteria.** On 4,639 held-out Ethereum transactions (1,022 positives), CUE achieved macro AP **0.57185**, pooled AP **0.83406** and undefined eight-window macro recall at 1% FPR, using **75.1%** fewer online tokens than Naive RAG. The grid produced 3 distinct cost/AP points; 11 of 11 prices strictly dominated Naive on both AP metrics and tokens.

Before each window, CUE estimates the incremental AP per token of a draft and revision against a local portfolio of historically preferred models. The local route makes zero model-service calls. All candidate recipes are available to every LLM arm.

| Policy | Macro AP | Pooled AP | Recall@1% FPR | Tokens/task |
|---|---:|---:|---:|---:|
| Deterministic Baseline | 0.48346 ± 0.00000 | 0.69014 ± 0.00000 | UNKNOWN | 0.0 ± 0.0 |
| Base Agent | 0.51852 ± 0.01655 | 0.72987 ± 0.03741 | UNKNOWN | 253.8 ± 2.4 |
| Naive RAG | 0.54392 ± 0.04217 | 0.79140 ± 0.04307 | UNKNOWN | 529.1 ± 4.1 |
| CUE-Agent (chosen) | 0.57185 ± 0.00160 | 0.83406 ± 0.01474 | UNKNOWN | 132.0 ± 0.9 |
| Rejected control | 0.51447 ± 0.00189 | 0.73957 ± 0.01325 | UNKNOWN | 132.0 ± 0.9 |
| Unfiltered control | 0.49833 ± 0.02314 | 0.75459 ± 0.01151 | UNKNOWN | 132.0 ± 0.9 |

Three independent GLM draws use the same eight chronological windows. Standard deviations measure sampling variation on this labeled case-control dataset. Generalization to card payments requires separate evidence.

Run `.venv/bin/python -m cue_agent --verify-repro` from the project root with the cached transactions and receipts. [Results](RESULTS.md) · [Curve](docs/lambda_pareto.svg) · [中文](README_CN.md)
