# CUE risk agent

CUE estimates whether a second GLM call, informed by a historical experiment, improves fraud detection enough to pay for itself. All three agent arms start from the same sampled LightGBM feature plan in each task and repeat. [中文](README_CN.md)

On 11 held-out tasks with three draws per task, CUE changed OOT AP by **-0.20477** and saved **554.4 tokens per task** against same-draft Naive RAG. At λ*=0.00001 it applied 0, abstained 33 and rejected 0 times. 0 of 11 grid points used fewer tokens with at least equal AP.

| Arm | OOT AP | Recall@1% FPR | Tokens / task | Net utility |
|---|---:|---:|---:|---:|
| 1_Deterministic_Baseline | 0.29359 ± 0.00000 | 0.33333 ± 0.00000 | 0.0 ± 0.0 | 0.00000 ± 0.00000 |
| 2_Base_Agent | 0.08195 ± 0.04295 | 0.11212 ± 0.03674 | 1702.5 ± 1391.3 | -0.22867 ± 0.03545 |
| 3_Naive_RAG_Agent | 0.28672 ± 0.05015 | 0.40505 ± 0.04289 | 2256.8 ± 1379.8 | -0.02944 ± 0.03639 |
| 4_CUE_Agent | 0.08195 ± 0.04295 | 0.11212 ± 0.03674 | 1702.5 ± 1391.3 | -0.22867 ± 0.03545 |

Each repeat averages eleven tasks. The table reports means and sample standard deviations over three repeats. Utility is AP above the fixed script minus 0.00001 times billed tokens. Each task has one fitted deterministic control shared across repeats.

## Run

Use the project’s local Python environment. Configure `OPENAI_BASE_URL`, `CUE_MODEL=glm-5.3-flash` and `OPENAI_API_KEY` in a mode-600 local `.env`. The experiment reads cached `data/creditcard.csv`. Use a fresh output directory for every independent run.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m cue_agent --runs 3 --curve-out outputs/new_run/lambda_pareto.csv --export-dpo outputs/new_run/dpo_trajectories.jsonl
```

The chronological stages contain a historical card library, thirteen development tasks, eleven calibration tasks and eleven evaluation tasks. The fixed baseline uses V1–V28 and Amount. Seven optional operators and three tree hyperparameters plus class weighting define the search space. Raw elapsed seconds stay out of the model matrix.

Naive RAG retrieves from the full history pool and always revises. CUE retrieves audited cards, prioritizes historical joint gains, and applies a calibrated ridge-score policy. Abstention and rejection retain the shared draft with zero additional live API cost. Other prices are evaluated using separately identified counterfactuals when necessary. [Cost/AP and action fractions](docs/lambda_pareto.svg) · [Results](RESULTS.md) · [Handoff](AI_HANDOFF/02_REPORT.md) · [Dataset](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data)
