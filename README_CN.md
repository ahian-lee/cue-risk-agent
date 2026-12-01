# CUE 风控特征实验

拿到初稿后，要不要额外付一次 GLM 调用，参考历史经验改写？CUE 用历史分叉的真实未来 AP 增量和实际 token 成本学习这个决定。[English](README.md)

在 11 个留出任务 × 3 轮中，CUE 相对同初稿 Naive RAG 的 OOT AP 差为 **-0.20477**，平均每任务少用 **554.4 tokens**。在预设 λ*=0.00001 下，33 次决策中应用 0 次、弃权 33 次、拒绝 0 次。11 个 λ 中有 0 个点同时省 token 且 AP 至少持平。覆盖率和成本随 λ 单调不增。应用比例在整个价格网格上持平，未观察到所期望的应用阶梯。网格对应 1 个不同的成本–AP 坐标。在 λ* 保留了全部初稿。与 Naive 的任何成绩差均来自跳过改写。

| Arm | OOT AP | Recall@1% FPR | Tokens / task | Net utility |
|---|---:|---:|---:|---:|
| 1_Deterministic_Baseline | 0.29359 ± 0.00000 | 0.33333 ± 0.00000 | 0.0 ± 0.0 | 0.00000 ± 0.00000 |
| 2_Base_Agent | 0.08195 ± 0.04295 | 0.11212 ± 0.03674 | 1702.5 ± 1391.3 | -0.22867 ± 0.03545 |
| 3_Naive_RAG_Agent | 0.28672 ± 0.05015 | 0.40505 ± 0.04289 | 2256.8 ± 1379.8 | -0.02944 ± 0.03639 |
| 4_CUE_Agent | 0.08195 ± 0.04295 | 0.11212 ± 0.03674 | 1702.5 ± 1391.3 | -0.22867 ± 0.03545 |

三次重复均先对 11 个任务等权平均，再计算跨轮均值和样本标准差。净效用以同任务确定性基线为零点，扣除 λ* × 实付 tokens。确定性脚本在每个任务训练一次，三轮共享该固定对照。

## 运行

在项目根目录使用本地 `.venv`，将 `OPENAI_BASE_URL`、`CUE_MODEL=glm-5.3-flash` 和 `OPENAI_API_KEY` 放在本地权限为 600 的 `.env`。实验使用缓存 `data/creditcard.csv`。每次新实跑指定一个全新的输出目录。

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m cue_agent --runs 3 --curve-out outputs/new_run/lambda_pareto.csv --export-dpo outputs/new_run/dpo_trajectories.jsonl
```

历史库、开发、校准、评估严格按时间先后分离。开发 13 个任务拟合成对 AP 增量，校准 11 个任务估计收益与成本区间。初稿和默认模型的验证 AP 都在门控前可见。Naive 用全库表面相似度检索。CUE 使用经核验的历史卡，优先取历史验证和 OOT 均提升的卡。净效用下界大于零才付费改写。区间跨零就弃权，上界小于零就拒绝。弃权或拒绝都直接沿用初稿。

[曲线](docs/lambda_pareto.svg) · [实测结果](RESULTS.md) · [交接报告](AI_HANDOFF/02_REPORT.md) · [数据来源](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data)
