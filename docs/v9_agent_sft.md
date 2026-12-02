# 给 CUE-Agent 的改写决策做 SFT

本轮选择原始信用卡建模实验中的一个 Agent 动作：面对已有 LightGBM 初稿和一条已验证经验，是保留初稿，还是请 GLM 多改写一次？微调对象为本地 Qwen3-4B 路由器。实际远程改写依旧由归档的 GLM 负责，统计门控保留独立的弃权能力。上一轮逐笔交易 SFT 回答了另一个问题。

## 数据和监督

使用 `outputs/round3_live` 的同初稿分叉，按项目的既有价格计算“改写后 OOT AP − 初稿 OOT AP − 0.00001 × 改写 tokens”。正值监督 A（改写），其余监督 B（保留）。输入含初稿方案、决策时的验证指标、经核验的早期经验及其历史收益。当前任务的 OOT 指标和事后实际 token 数只用于制标签、事后评估。特征中每个历史卡片的 OOT 增益均来自更早的经验池。

- 训练用早期 13 个时间窗的 39 个初稿，15 个值得改写。同期多个初稿共享市场环境。
- 后续 11 窗、33 个初稿用于校准，其中 10 个值得改写。训练固定三轮并保存最后一步，校准标签不参与梯度更新或选轮次。初始化自原始 Qwen3-4B 权重。QLoRA rank 8、有效批量 4、学习率 0.0001，30 次更新，耗时 27.8 秒。
- 评估用再后面 11 窗、33 个初稿。动作先根据可见信息作出，再关联 `outputs/round3/decisions.jsonl` 中的 base 和 always_verified 同起点真实 GLM/LightGBM 结果。原版 CUE 按自己当时的决定选择同一对分支，逐项核对净效用。总计有 18 个初稿值得改写。这是对既有实验的配对回放，实验期间远程请求数为零。
- 原版 Qwen 和 SFT Qwen 均使用 FP32 A/B 投影。各自以训练分数的中位数分两组，在另一批校准窗口内按窗等权估计净收益均值及 t 区间（每侧 5%，至少四个窗）。下界大于零才 apply，上界小于零才 reject，其余 abstain。这里的区间仅是小样本校准，不能视为线上收益保证。

## 任务级实测

| 策略 | 33 个初稿中选择改写 | 平均下游 OOT AP | 每个初稿平均额外 GLM tokens | 相对保留初稿的平均净收益 |
|---|---:|---:|---:|---:|
| 保留初稿 | 0 | 0.0819 | 0.0 | 0.0000 |
| 全部使用已验证经验改写 | 33 | 0.2144 | 531.1 | +0.1271 |
| 原版 CUE | 14 | 0.1867 | 222.6 | +0.1025 |
| 原版 Qwen 加独立校准 | 0 | 0.0819 | 0.0 | 0.0000 |
| SFT Qwen 加独立校准 | 0 | 0.0819 | 0.0 | 0.0000 |

每行按配对初稿等权平均，tokens 取对应分支的历史真实回执，均不含共享初稿和本地 Qwen 的推理成本。原版 CUE 的 14 次改写中有 10 次净收益为正。SFT 的两个校准区间都跨零，因此 33 次都弃权。仅使用原始 A/B 分数的 0.5 分界时，未微调模型全部选改写，微调模型全部选保留。把值得改写的初稿排到前面的 AP 从 0.610 到 0.693，这是路由排序指标，与表里的下游风控 AP 分别计算。本地 SFT 路由每个初稿的暖推理中位耗时约 89 ms。一次训练、11 个已用于历史对照的评估窗，不能推断新的时间段会有同样排序收益。[全部结果](../results/v9_agent_sft/summary.csv) · [校准区间](../results/v9_agent_sft/calibration.json) · [路由分数诊断](../results/v9_agent_sft/diagnostics.json)

## 复现

```bash
.venv/bin/python scripts/sft_cue_gate.py data --output outputs/agent_replay_data
.venv/bin/python scripts/sft_trade_qwen.py --model "$PWD/data/qwen3-4b-hf" \
  --data outputs/agent_replay_data --epochs 3 --batch-size 4 --effective-batch 4 --output outputs/agent_replay_fit
.venv/bin/python scripts/sft_cue_gate.py evaluate --adapter outputs/agent_replay_fit/adapter --output outputs/agent_replay_eval
```

已训练的适配器在 `outputs/v9_agent_sft/training/adapter/`，逐初稿分数和分支选择在 `outputs/v9_agent_sft/replay/`。原版 CUE 仍为原实验策略。
