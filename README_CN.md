# CUE 风控特征实验

在与第二轮相同的 33 份 GLM 初稿上，偏好锚点在零额外 LLM 调用下达到 **58.18%** 宏召回，高于 Naive RAG 的 **40.51%**。付费门控恢复了分级决策，宏召回为 **29.39%**。

| 策略 | 宏 OOT AP | Recall@1% FPR | tokens/任务 | 净效用 |
|---|---:|---:|---:|---:|
| 确定性脚本 | 0.29359 ± 0.00000 | 0.33333 ± 0.00000 | 0.0 ± 0.0 | 0.00000 ± 0.00000 |
| 共享 GLM 初稿 | 0.08195 ± 0.04295 | 0.11212 ± 0.03674 | 1702.5 ± 1391.3 | -0.22867 ± 0.03545 |
| Naive RAG | 0.28672 ± 0.05015 | 0.40505 ± 0.04289 | 2256.8 ± 1379.8 | -0.02944 ± 0.03639 |
| 缺口 + pooled bootstrap | 0.18668 ± 0.11654 | 0.29394 ± 0.13677 | 1925.0 ± 1417.5 | -0.12616 ± 0.10238 |
| 初稿与默认模型验证选优 | 0.35930 ± 0.05642 | 0.41515 ± 0.07767 | 1702.5 ± 1391.3 | 0.04869 ± 0.04644 |
| 验证选优 + 偏好锚点 | 0.45250 ± 0.04867 | 0.58182 ± 0.05845 | 1702.5 ± 1391.3 | 0.14189 ± 0.03785 |

每轮先平均 11 个任务，再对三轮取均值和样本标准差。当前结论限于历史任务宏平均。锚点的 pooled AP 为 0.23608，低于 Naive 的 0.31950。

事后把锚点换成 rejected 端，宏召回仍有 53.64%，宏 AP 为 0.48996。历史候选加验证选优本身贡献了收益，偏好方向的独立优势仍待验证。

## 使用

```sh
.venv/bin/python -m pytest -q
# 读取已采样的三轮初稿。新目录会补采尚未缓存的真实反事实。
.venv/bin/python -m cue_agent --paired-source outputs/round2_run --output-dir outputs/new_comparison
# 只执行本地锚点策略，输入已采样初稿及导出的策略。
.venv/bin/python -m cue_agent --paired-source outputs/round2_run --anchor-policy outputs/round3/anchor_policy.json --output-dir outputs/new_local
# 新的四臂真实实跑；第二轮算法可加 --legacy-gate。
.venv/bin/python -m cue_agent --runs 3 --curve-out outputs/new_live/lambda_pareto.csv --export-dpo outputs/new_live/dpo_trajectories.jsonl
```

标准入口基于验证 AP 缺口与配对整窗 bootstrap 判定是否再调用 GLM。扩展比较另行评估开发/校准偏好库和默认模型兜底。本地模式使用已导出的锚点策略和原始初稿回执，不需要模型凭证。真实调用使用 mode-600 的本地 .env 中已有的 OPENAI_BASE_URL、CUE_MODEL、OPENAI_API_KEY。数据缓存位于 data/creditcard.csv。

[结果表](RESULTS.md) · [实验及论文来源](AI_HANDOFF/02_REPORT.md) · [效果与成本曲线](docs/lambda_pareto.svg) · [English](README.md)
