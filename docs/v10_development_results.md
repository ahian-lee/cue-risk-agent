# 同预算与前向偏好实验

本轮按用户决定保留原门槛。全部 Mt. Gox 工作只读取已有开发 CSV，或从作者公开源文件中下载**早于原开发段**的独立字节范围。未读取 48,239 笔封存交易及包含它们的混合文件。

## 每轮三次真实候选拟合的共同回放

同一 40,521 笔、8 个开发窗、3 轮。所有适配方案都在每轮恰好拟合 3 个新候选，跳过时复用已拟合的模型。原有 V5 会在历史窗口重新拟合缓存配方，本对照将实际拟合次数也对齐。周期、随机、预测收益和预测单位成本收益使用同一批归档 GLM 提案，消除了提案采样差异。随机搜索、固定重训和洗售检测器进一步共享收益路由的刷新时点。归档返回无效的提案按预定固定重训练填满同一预算，并记录 fallback。Count-based budget 刻画刷新次数，token 和计算秒数仍按实际分别统计。

| 即时标签策略 | Pooled AP | 命中 | 误报 | 等价 GLM tokens/轮 |
|---|---:|---:|---:|---:|
| 冻结本地，零次刷新 | .2243 | 284.0 | 488.0 | 0 |
| 周期刷新 | .2403 | 281.3 | 525.0 | 1,573 |
| 随机选时 | .2368 | 257.0 | 486.7 | 1,579 |
| CUE 预测收益 | .2526 | 307.7 | 436.3 | 1,564 |
| 成本感知（预测收益 / 预测 tokens） | .2526 | 307.7 | 436.3 | 1,564 |
| 无 LLM 随机特征与超参搜索 | .2552 | 353.3 | 493.0 | 0 |
| 固定配置近期重训 | .2507 | 318.0 | 461.0 | 0 |
| Mt. Gox 专用 RF 的因果输入适配版 | .2418 | 363.0 | 623.0 | 0 |

CUE 胜过周期和随机选时；对无 LLM 搜索，少了约 57 个误报，也少抓约 46 笔。每次 GLM 开销相近，成本感知策略在这些窗口做出了相同的选择。这里的等价 tokens 来自历史返回，重放过程实际发出零个远程请求。随机森林沿用论文作者的 100 棵树、最大深度 5、sqrt 和 balanced 权重。改用统一的可因果使用的特征、时间切分和事前阈值，未使用其按目标标签选择成交量误差最小阈值的评估步骤。[作者实现](https://github.com/niuniu-zhang/nft_wash_trading/blob/92b615206a8de49471d19c4cf9b3244847866b15/scripts/gox_ml_run.py) · [逐轮明细](../results/v10_development/controls_runs.csv)

标签延迟一整窗时，CUE 的 AP 为 .238，周期 .245；延迟两窗时为 .249 对 .244。训练、混合权重守门、阈值估计都退到已成熟的窗口，路由器和成本预测器也排除尚未成熟的拟合目标。市场漂移统计仍允许使用已发生的无标签交易。窗口延迟是情景假设，未获得真实标签到达日志。[各延迟与专项切片](../results/v10_development/controls_summary.csv)

使用相邻两窗的配对区块重抽样，CUE 对周期的平均**窗口 AP**差为 +.0099，95% 区间 [+ .0023, +.0231]，对非 LLM 搜索为 −.0030，区间 [−.0111, +.0071]。Pooled AP 与窗口等权 AP 是两种指标。原开发区仅 2 个高波动窗，不能稳定估计双窗区间，缺失项保留为空。三轮共享相同交易，不将 24 个运行窗口当作 24 个独立市场。[窗口配对区间](../results/v10_development/controls_intervals.csv)

## 导出偏好 → 训练 → 冻结 → 后续窗口

- **Ethereum**。直接消费已导出的 42 个 chosen/rejected，固定 L2 成对逻辑回归，按先前窗口统计和当期初稿选择配方。保存策略文件后才运行后续 4,639 笔（8 个互不重叠的区块窗）。Pooled AP 是 .8016，原始初稿 .7299，均匀集成 .7960。使用历史负例分位阈值时，偏好策略命中 509.3、误报 19.0；均匀集成命中 511、误报 6。逐窗 AP 差对初稿的相邻两窗区间为 [−.0256, +.1718]。8 窗中有 2 窗无正例，Pooled AP 包含全部交易，有正例的宏 AP 对比只覆盖 6 窗。这段是新策略的时间外复评，V4 已发表过这批交易的其他策略结果。[逐轮数据](../results/v10_development/ethereum_runs.csv)
- **Mt. Gox 新开发段**。取同一公开文件更早的 32 MiB，得到 188,333 笔。前期拟合并校准五个检测器，随后 12 个窗口产生 120 个成对偏好。训练程序只读取训练截止前的交易内容及切窗所需的时间列，将估计器和偏好策略落盘。独立进程在随后的 **16 个新窗、53,810 笔**上评估。偏好策略 AP .3530、552 TP / 541 FP；历史最优固定配方 .3520、551 / 551；上一窗 AP 最高者 .3550、559 / 558。偏好策略对历史最优固定配方的窗口 AP 差区间为 [−.0023, +.0045]，对均匀集成为 [+.0019, +.0138]。120 对仍只有 12 个训练窗。[结果](../results/v10_development/earlier_runs.csv) · [区间](../results/v10_development/earlier_intervals.csv)

## 两轮真实 GLM 开发迭代

两轮均重新发请求，每轮四种策略在八窗独立运行三次，仍用原九项判据。所有付费策略都能获得相同诊断和守门机制。A 将上一历史段漏报、误报的特征画像送给模型；B 在此基础上用两个前向子段中较差的业务收益选择混合权重。

| 版本 | CUE AP | CUE 命中 / 误报 | 规则 AP | 规则命中 / 误报 | CUE / 全调请求每轮 | 原门槛 |
|---|---:|---:|---:|---:|---:|---:|
| A 历史错误反馈 | .2493 | 306.7 / 466.7 | .2525 | 288.3 / 407.0 | 2 / 8 | 4/9 |
| B 保守守门 | .2527 | 285.7 / 388.0 | .2598 | 302.7 / 440.7 | 1 / 8 | 5/9 |

B 在波动切片的 AP 超过规则，同时漏掉更多正例。两轮均未满足开盲条件。等待超时的真实请求保留在物理请求数中，未知 token 用量保留未知。各版本四组的 mean/std 可由逐轮表复算。[九项判据](../results/v10_development/live_verdict.csv) · [B 逐轮指标](../results/v10_development/v5_market_robust_runs.csv)

## 复现

使用项目 .venv，在全新的输出根目录下依次运行。真实 GLM 两个命令需要项目凭证；其余模型对照可用本地归档离线完成。更早开发源文件已缓存时跳过下载。

```bash
root=outputs/v10_replay
mkdir "$root"
.venv/bin/python -m cue_agent.budget_controls "$root/mature_controls"
.venv/bin/python -m cue_agent.preference_policy train "$root/ethereum"
.venv/bin/python -m cue_agent.preference_policy evaluate "$root/ethereum"
.venv/bin/python -m cue_agent.forward_preferences train "$root/earlier"
.venv/bin/python -m cue_agent.forward_preferences evaluate "$root/earlier"
for version in feedback robust; do
  .venv/bin/python -m cue_agent.market --micro --marginal --revision "$version" --runs 3 --output-dir "$root/v5_market_$version"
done
.venv/bin/python -m cue_agent.development_stats "$root" "$root/tables"
```
