# CUE-Agent: Counterfactual Utility Gating & On-Demand Adaptation for Temporal Fraud Risk

[中文主页](README_CN.md) · [Full Results](RESULTS.md) · [Online Protocol](docs/v5_protocol.md) · [Cross-Model & Microsecond Scoring (V6)](docs/v6_business_fast.md) · [Pretrained Judges & Qwen3-4B SFT (V7/V8)](docs/v7_pretrained.md) · [Agent Routing SFT (V9)](docs/v9_agent_sft.md)

Temporal fraud and wash-trade detection faces a sharp production trade-off: static local tree ensembles degrade or spike false positives under distribution shift, per-transaction LLM scoring (`~70–650 ms`) is too slow for real-time authorization, and unconditional per-window LLM prompting (`Naive RAG` / `Always-LLM`) incurs unnecessary latency, token cost, and negative transfer.

**CUE-Agent** separates real-time transaction scoring from cost-aware inter-window adaptation:
1. **Real-Time Scoring Plane (`0` remote calls)**: Locally calibrated tree ensembles (`arcsinh` margin compression + validation Platt scaling) score individual transactions at **`44.86 µs` core P99**, applying alert thresholds pre-locked strictly at the 99th percentile of prior validation negatives.
2. **Inter-Window Adaptation Plane (`CUE` utility routing)**: Across chronological windows, CUE estimates counterfactual net utility $\Delta R_{\text{OOT}} - \lambda \cdot \text{Cost}$ to curate verified model portfolios (`chosen`) and trigger live LLM feature/adapter synthesis only when expected marginal return justifies cost. Skipped windows open **zero sockets (`9.04 ms` warm latency)**, and provider timeouts fall back **100% losslessly** to frozen local scores and thresholds.

---

## Pillar 1: One-Shot Chronological Blind Holdout on On-Chain Phishing Detection

Evaluated on **18,555 verified Ethereum transactions** (BlockSec `PTXPhish` ordered strictly by block height via public RPC). Model training, Platt calibration, portfolio ranking, and routing thresholds were frozen on the first 75% (13,916 transactions) and evaluated **once** on the untouched final 25% blind holdout (**4,639 transactions, 1,022 fraud positives**, 3 independent `glm-5.3-flash` runs):

| Policy | Macro OOT AP | Pooled OOT AP | Pooled Recall@1% FPR | 6-Supported-Window Macro Recall@1% FPR | Online Tokens/task |
|---|---:|---:|---:|---:|---:|
| Deterministic Baseline | 0.4835 ± 0.0000 | 0.6901 ± 0.0000 | 47.26% ± 0.00% | 50.21% ± 0.00% | 0.0 ± 0.0 |
| Base Agent | 0.5185 ± 0.0166 | 0.7299 ± 0.0374 | 50.23% ± 0.83% | 56.52% ± 0.05% | 253.8 ± 2.4 |
| Naive RAG | 0.5439 ± 0.0422 | 0.7914 ± 0.0431 | 51.04% ± 2.33% | 58.44% ± 4.00% | 529.1 ± 4.1 |
| **CUE-Agent (chosen)** | **0.5719 ± 0.0016** | **0.8341 ± 0.0147** | **54.31% ± 1.02%** | **59.39% ± 0.48%** | **132.0 ± 0.9** |
| Rejected control | 0.5145 ± 0.0019 | 0.7396 ± 0.0133 | 48.04% ± 1.19% | 54.30% ± 0.68% | 132.0 ± 0.9 |
| Unfiltered control | 0.4983 ± 0.0231 | 0.7546 ± 0.0115 | 51.73% ± 4.20% | 56.09% ± 2.77% | 132.0 ± 0.9 |

- **Pareto Dominance & Negative Controls**: `CUE-Agent` ranked first across Macro AP (`0.5719`), Pooled AP (`0.8341`), and Pooled Recall@1% FPR (`54.31%`) while cutting online tokens by **75.1%** vs `Naive RAG`. Sweeping $\lambda$ produced 3 distinct cost–AP staircase operating points (`132.0 → 66.6 → 0.0` tokens), strictly dominating `Naive RAG` at all 11 grid prices, and outperforming equal-budget `Rejected` (`+0.0945` Pooled AP) and `Unfiltered` controls while exporting 42 verified DPO preference pairs.
- **Scope & Statistical Notes**: Positive counts across the 8 equal-size holdout windows were `368, 384, 235, 29, 2, 4, 0, 0`; because the last two windows contained zero positives, unweighted 8-window macro recall has two `0/0` undefined denominators (`UNKNOWN`), so pooled recall and 6-supported-window macro recall are reported explicitly. Under an 8-window Bonferroni paired-$t$ bound, `chosen` exceeded `unfiltered` (`+0.00029` lower bound) while the `n=8` Macro AP lower bound against `rejected` slightly crossed zero (`-0.01291`).

![Cost-AP Pareto Frontier on Ethereum Holdout](docs/lambda_pareto.svg)

---

## Pillar 2: Online Zero-Request Routing & Pre-Locked Threshold Evaluation

Evaluated on **40,521 chronological Mt. Gox development validation trades** (**6,417 labeled wash trades**, with the subsequent **48,239 trades kept strictly sealed**) under pre-locked 99th-percentile validation-negative alert thresholds. `CUE-Router` cut physical HTTP requests by **66.7%** and reduced mean per-window strategy execution time from **3,497 ms to 1,332 ms (−61.9%)** versus calling every window; compared with the frozen local ensemble, CUE caught **6.7 more wash trades** and generated **51.0 fewer false alerts** per run.

### All eight development validation windows

| Policy | Pooled AP | Macro AP | Recall (%) | FPR (%) | TP | FP | HTTP calls | Tokens/window | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Local Ensemble | 0.2243 ± 0.0000 | 0.2294 ± 0.0000 | 4.43 ± 0.00 | 1.43 ± 0.00 | 284.0 ± 0.0 | 488.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 19.3 ± 2.5 |
| Simple Rule Router | 0.2456 ± 0.0184 | 0.2444 ± 0.0130 | 4.44 ± 0.03 | 1.27 ± 0.14 | 285.0 ± 1.7 | 433.0 ± 49.2 | 2.0 ± 0.0 | 131.3 ± 0.6 | 975.6 ± 258.8 |
| Always-LLM | 0.2551 ± 0.0009 | 0.2492 ± 0.0016 | 4.63 ± 0.30 | 1.18 ± 0.08 | 297.0 ± 19.1 | 401.3 ± 27.3 | 8.0 ± 0.0 | 523.5 ± 0.3 | 3496.9 ± 235.3 |
| CUE-Router | 0.2533 ± 0.0032 | 0.2486 ± 0.0021 | 4.53 ± 0.35 | 1.28 ± 0.11 | 290.7 ± 22.1 | 437.0 ± 37.6 | 2.7 ± 0.6 | 174.3 ± 37.7 | 1331.8 ± 255.6 |

### Two windows flagged for disagreement or drift

| Policy | Pooled AP | Macro AP | Recall (%) | FPR (%) | TP | FP | HTTP calls | Tokens/window | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Local Ensemble | 0.1906 ± 0.0000 | 0.1903 ± 0.0000 | 1.73 ± 0.00 | 0.44 ± 0.00 | 23.0 ± 0.0 | 39.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.6 ± 3.2 |
| Simple Rule Router | 0.1917 ± 0.0018 | 0.1931 ± 0.0040 | 2.38 ± 0.61 | 0.71 ± 0.27 | 31.7 ± 8.1 | 62.7 ± 23.5 | 2.0 ± 0.0 | 525.3 ± 2.5 | 2880.8 ± 235.5 |
| Always-LLM | 0.1902 ± 0.0026 | 0.1921 ± 0.0022 | 3.08 ± 0.57 | 0.95 ± 0.12 | 41.0 ± 7.5 | 83.7 ± 11.0 | 2.0 ± 0.0 | 521.3 ± 1.2 | 3201.4 ± 253.9 |
| CUE-Router | 0.1901 ± 0.0074 | 0.1920 ± 0.0063 | 2.45 ± 0.30 | 0.77 ± 0.13 | 32.7 ± 4.0 | 67.7 ± 11.6 | 1.0 ± 0.0 | 263.7 ± 0.8 | 1604.5 ± 135.5 |

- **Instrumentation & Scope**: Means and sample standard deviations across three independent live API runs on identical trades. Skipped windows open zero sockets (`9.04 ms` warm latency), and 3/3 injected HTTP timeouts fell back identically to local scores and thresholds. Overall, `CUE-Router` achieved higher Pooled AP (`0.2533` vs `0.2456`) and higher TP (`290.7` vs `285.0`) with lower variance than the simple drift/disagreement rule, with 4 additional false alerts per run and 2 more calls across 3 runs; on the 2 pre-flagged volatile windows, the simple rule had slightly higher slice AP (`0.1917` vs `0.1901`), and exhaustive 163-mask search showed static pre-locked quantiles induce an unavoidable FP floor when recall rises under sharp shift—so the 48,239-trade holdout remains sealed per pre-registration.

![True and false alerts in flagged development windows](docs/v5_alerts.svg)

---

## Extended Studies: Cross-Model Routing, Microsecond Cascade & Qwen3-4B SFT

- **[V6 Generator Swap & Microsecond Scoring](docs/v6_business_fast.md)**: Head-to-head `GLM-5.3-Flash` vs `DeepSeek-V4.1-Flash` evaluation across trade-count and BTC-volume metrics, plus single-trade CPU latency benchmarks (`44.86 µs` P99 for dual LightGBM, `3.95 µs` for a 24-unit neural head).
- **[V7/V8 Local Pretrained Judges & Qwen3-4B QLoRA SFT](docs/v7_pretrained.md)**: Fine-tuning `Qwen3-4B` on a single RTX 4090 calibrated mean risk scores from `98.0%` to `19.0%` (`18.6%` true base rate, Brier `0.7830 → 0.1507`) and resolved BF16 readout quantization collapse (`5` discrete levels $\rightarrow$ `510` continuous levels via FP32 A/B projection).
- **[V9 Agent Revision Routing SFT](docs/v9_agent_sft.md)**: QLoRA fine-tuning `Qwen3-4B` on counterfactual net-utility labels (`89 ms` median latency) improved revision-candidate ranking AP from `0.610` to `0.693`.

---

## Quick Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m cue_agent --verify-repro
```
