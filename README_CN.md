# CUE-Agent · 交易欺诈识别

**独立盲测未通过全部验收，未封板。** 锁定策略在 4,639 笔末段交易（1,022 个正例）上获得 Macro AP **0.57185**、Pooled AP **0.83406**。8 窗宏 Recall@1% FPR 为 **UNKNOWN**。相对 Naive RAG 节省 **75.1%** 的线上 LLM tokens。价格扫描有 3 个不同实测成本–AP 工作点，11/11 个价格同时严格支配 Naive 的两项 AP 与成本。

CUE 把历史交易回测中表现较好的模型方案保存在本地。在新窗口开始前，它估计两次 GLM 调用相对本地方案的增量 AP/token，再决定是否付费。免费路径只用历史候选。付费路径结合历史候选、GLM 初稿和改写。

| Policy | Macro AP | Pooled AP | Recall@1% FPR | Tokens/task |
|---|---:|---:|---:|---:|
| Deterministic Baseline | 0.48346 ± 0.00000 | 0.69014 ± 0.00000 | UNKNOWN | 0.0 ± 0.0 |
| Base Agent | 0.51852 ± 0.01655 | 0.72987 ± 0.03741 | UNKNOWN | 253.8 ± 2.4 |
| Naive RAG | 0.54392 ± 0.04217 | 0.79140 ± 0.04307 | UNKNOWN | 529.1 ± 4.1 |
| CUE-Agent (chosen) | 0.57185 ± 0.00160 | 0.83406 ± 0.01474 | UNKNOWN | 132.0 ± 0.9 |
| Rejected control | 0.51447 ± 0.00189 | 0.73957 ± 0.01325 | UNKNOWN | 132.0 ± 0.9 |
| Unfiltered control | 0.49833 ± 0.02314 | 0.75459 ± 0.01151 | UNKNOWN | 132.0 ± 0.9 |

同一批交易的三次 GLM 独立采样，共享确定性模型和冻结策略。各轮先对 8 个连续时间窗口计算等权宏指标，再拼接该轮全部交易算 pooled AP。表内为跨三轮均值 ± 样本标准差。末段各窗正例数为 368、384、235、29、2、4、0、0。Macro AP 保留所有窗口，零正例窗遵循 sklearn 的 AP=0 约定。宏召回的两个分母为零，不能据此宣称召回验收通过。

离线复核命令为 `.venv/bin/python -m cue_agent --verify-repro`。从仓库根目录执行，需要本地缓存的交易、冻结策略和真实 API 回执。

[完整结果](RESULTS.md) · [λ 曲线](docs/lambda_pareto.svg) · [终审报告](AI_HANDOFF/02_REPORT.md)
