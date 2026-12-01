# CUE risk agent

On 33 shared GLM drafts across 11 chronological fraud-detection tasks, retrieving locally executable plans from offline preference pairs reached **58.18% macro recall at 1% FPR**, versus **40.51%** for unconditional Naive RAG. The anchor policy consumed the draft tokens alone (1,702.5 per task), saving 554.4 tokens on average. It fit roughly three extra LightGBM models locally. Selecting only between the draft and the deterministic baseline already reached 41.52% recall.

The paid CUE gate groups drafts by their validation AP shortfall against a deterministic model. A paired whole-task bootstrap estimates the net gain in pooled AP at each token price. At the reference price it refined 14 of 33 drafts and reached 29.39% macro recall. The observed price grid had no paid CUE point dominating Naive RAG.

The macro AP advantage for anchors (0.45250 vs 0.28672) reversed on pooled AP after validation-negative rank calibration (0.23608 vs 0.31950). All comparisons reuse the previous study’s windows with 23 distinct held-out frauds. Future-window generalization remains unverified.

A post-hoc negative control using the rejected sides with the same retrieval width reached 53.64% recall and 0.48996 macro AP. The preferred side helped observed recall, while the control had higher AP.

## Run

Use the local virtual environment and the cached transaction file. Use a fresh output directory for each run.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m cue_agent --paired-source outputs/round2_run --output-dir outputs/new_comparison
.venv/bin/python -m cue_agent --paired-source outputs/round2_run --anchor-policy outputs/round3/anchor_policy.json --output-dir outputs/new_local
.venv/bin/python -m cue_agent --runs 3 --curve-out outputs/new_live/lambda_pareto.csv --export-dpo outputs/new_live/dpo_trajectories.jsonl
```

Local anchor replay uses only draft receipts, the exported policy and the dataset. Paid comparisons use the configured GLM service for missing branches. The default four-arm run uses the gap/pooled gate. Use `--legacy-gate` to reproduce the previous selector. [中文](README_CN.md) · [Results](RESULTS.md) · [Experiment report and research sources](AI_HANDOFF/02_REPORT.md)
