# CUE-Agent · on-demand transaction risk scoring

On 40,521 chronological Mt. Gox development trades, CUE cut GLM calls by **66.7%** and reduced strategy execution time from **3,497 ms to 1,332 ms per window** versus calling every window. Compared with the frozen local ensemble, CUE caught 6.7 more wash trades and generated 51 fewer false alerts per run. Compared with a simple drift rule, CUE caught 5.7 more with four additional false alerts and two more calls across three runs. In the two flagged windows the rule had higher AP. These results support conditional execution but do not establish that learned routing should replace the rule.

## All eight development validation windows

| Policy | Pooled AP | Macro AP | Recall (%) | FPR (%) | TP | FP | HTTP calls | Tokens/window | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Local Ensemble | 0.2243 ± 0.0000 | 0.2294 ± 0.0000 | 4.43 ± 0.00 | 1.43 ± 0.00 | 284.0 ± 0.0 | 488.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 19.3 ± 2.5 |
| Simple Rule Router | 0.2456 ± 0.0184 | 0.2444 ± 0.0130 | 4.44 ± 0.03 | 1.27 ± 0.14 | 285.0 ± 1.7 | 433.0 ± 49.2 | 2.0 ± 0.0 | 131.3 ± 0.6 | 975.6 ± 258.8 |
| Always-LLM | 0.2551 ± 0.0009 | 0.2492 ± 0.0016 | 4.63 ± 0.30 | 1.18 ± 0.08 | 297.0 ± 19.1 | 401.3 ± 27.3 | 8.0 ± 0.0 | 523.5 ± 0.3 | 3496.9 ± 235.3 |
| CUE-Router | 0.2533 ± 0.0032 | 0.2486 ± 0.0021 | 4.53 ± 0.35 | 1.28 ± 0.11 | 290.7 ± 22.1 | 437.0 ± 37.6 | 2.7 ± 0.6 | 174.3 ± 37.7 | 1331.8 ± 255.6 |

## Two windows flagged for disagreement or drift

| Policy | Pooled AP | Macro AP | Recall (%) | FPR (%) | TP | FP | HTTP calls | Tokens/window | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Local Ensemble | 0.1906 ± 0.0000 | 0.1903 ± 0.0000 | 1.73 ± 0.00 | 0.44 ± 0.00 | 23.0 ± 0.0 | 39.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 16.6 ± 3.2 |
| Simple Rule Router | 0.1917 ± 0.0018 | 0.1931 ± 0.0040 | 2.38 ± 0.61 | 0.71 ± 0.27 | 31.7 ± 8.1 | 62.7 ± 23.5 | 2.0 ± 0.0 | 525.3 ± 2.5 | 2880.8 ± 235.5 |
| Always-LLM | 0.1902 ± 0.0026 | 0.1921 ± 0.0022 | 3.08 ± 0.57 | 0.95 ± 0.12 | 41.0 ± 7.5 | 83.7 ± 11.0 | 2.0 ± 0.0 | 521.3 ± 1.2 | 3201.4 ± 253.9 |
| CUE-Router | 0.1901 ± 0.0074 | 0.1920 ± 0.0063 | 2.45 ± 0.30 | 0.77 ± 0.13 | 32.7 ± 4.0 | 67.7 ± 11.6 | 1.0 ± 0.0 | 263.7 ± 0.8 | 1604.5 ± 135.5 |

Means and sample standard deviations across three independent provider runs on the same trades. Each scorer sets its threshold using the 99th percentile of previous validation negatives. Calls are totals per run. Token and latency averages include skipped windows. Wall times cover local scoring, adapter fitting and provider waits after shared features and diagnostics are ready. Raw ingestion and model cold starts are outside that interval. The later 48,239 trades remain sealed.

![True and false alerts in flagged development windows](docs/v5_alerts.svg)

Run `.venv/bin/python -m cue_agent --verify-repro` with the archived data and receipts. For a live Ethereum stream, keep one `cue_agent.drift.OnlineRunner` across windows. A skip opens zero sockets. A timeout returns the original local scores and alert threshold.

[Results](RESULTS.md) · [Protocol and commands](docs/v5_protocol.md) · [中文](README_CN.md)
