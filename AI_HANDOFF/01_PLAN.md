# CUE-Agent 终极封板结果军令状（01_PLAN · Outcome Mandate）

## 1. 任务目标与核心意图（Goal & Intent）

- **战略目标（只看最终硬战果，不干预实现过程）**：交付一个在真实时序金融风控场景下**全面跑赢基线、帕累托优势确凿、消融归因闭环、可直接作为顶配 Agent 算法岗位代表作**的 `cue-agent` 正式版。
- **核心结果契约（必须全部在真实数据与真实模型上达成，不达标不准交差）**：
  1. **主表全维度同向胜出**：在**此前轮次从未用于调参的全新独立时间盲测集（Untouched Final Holdout）**上，经 $\ge 3$ 次独立运行，`CUE-Agent` 的 **Macro OOT PR-AUC**、**Pooled OOT PR-AUC**、**Recall@1%FPR** 三项核心业务指标必须**同时严格高于** `Deterministic Baseline`、`Base Agent` 与 `Naive RAG`，且线上平均每任务 LLM Token 消耗较 `Naive RAG` **至少降低 20% 以上**（严禁再出现“宏 AP 赢但 Pooled AP 输”的指标分裂）。
  2. **真实阶梯形 $\lambda$ 帕累托曲线**：扫描成本惩罚 $\lambda$ 生成的效果-成本曲线必须呈现**至少 3 个以上不同的实测 `(Tokens, OOT PR-AUC)` 阶梯工作点**（随 $\lambda$ 增大，触发率与 Token 消耗单调不增），且存在**实测同时在 Macro OOT PR-AUC、Pooled OOT PR-AUC 与 Token 成本上严格帕累托支配 `Naive RAG`** 的工作点。
  3. **偏好筛选方向自证有效**：在负对照消融中，经反事实净效用筛出的正向经验（`chosen`）必须**实测跑赢**反向淘汰端（`rejected`）与未筛选候选，证明性能提升确实来自效用机制而非盲目扩充候选池。
- **职责边界**：
  - **产品与终审验收官（AGY）**：锁死上述最终验收指标与反作弊红线，不指定具体代码写法，只对最终落盘证据做逐项严审。
  - **主执行引擎（Codex `GPT-6.2-Astra ultra`）**：拥有 100% 技术自主权——可自主重构门控/级联架构、改进跨窗口校准与选优算法、自主拉取正例规模更充足的公开真实时序欺诈数据集（若原数据集尾部 23 正例统计功效不足），在开发/校准阶段反复自检迭代，直至所有硬指标达标后再执行唯一一次终极盲测并交付。

---

## 2. 执行环境与上下文边界（Environment & Context）

- **执行位置**：`4090-dilab:/home/user/projects/cue-risk-agent`（独立虚拟环境 `.venv`，绑定隔离仓库 `ahian-lee/cue-risk-agent`）。
- **模型接口**：继续通过本地已忽略的 `.env` 调用真实 `glm-5.3-flash`（`https://ark.cn-beijing.volces.com/api/coding/v3`），按服务端真实 `usage.total_tokens` 记账；**严禁在任何代码、日志、Git 提交或报告中泄露 API Key**。
- **必读上下文**：`RESULTS.md`、`AI_HANDOFF/02_REPORT.md`（审视前三轮已暴露的统计功效、跨窗口分数并列与付费/离线脱节问题）、`src/cue_agent/metrics.py` 及 `tests/test_cue_*.py`（保持旧基础契约兼容）。

---

## 3. 第一性原理与奥卡姆剃刀约束（First Principles & Occam's Razor）

- **结果导向，过程放权**：不限定你用何种具体数学公式或模块拆分，只要架构简洁、可复现、易于人类阅读理解。
- **数据功效第一性原理**：若仅含 23 个欺诈正例的微切片无法提供统计显著的评估功效，允许直接引入或扩充公开真实的时序风控交易数据集（必须为真实公开交易数据并缓存于 `data/`，严禁人工合成假数据），确保开发、校准与全新终极盲测集各自具备充足的正样本规模与严格的时间先后隔离。

---

## 4. 反过度工程与反造假红线（Hard Prohibitions）

- **严禁造假凑数（一票否决）**：严禁硬编码指标、严禁针对盲测集挑种子/挑窗口删样本、严禁任何跨时间窗未来信息泄漏、严禁把离线实验采集成本漏记或篡改线上计费规则。
- **严禁半成品交差**：若某次内部开发/校准验证发现指标分裂、负对照打平或 $\lambda$ 曲线退化，执行端必须在开发/校准集上自行诊断并继续迭代算法，**不得将未达标结果直接甩回交差**（除非在穷尽方案后给出严格的数学不可能证明）。
- **严禁在终极盲测集上反复试跑**：所有算法调优必须在开发/校准集闭环定型，最终独立盲测集**只允许锁定超参正式评估一次**并如实记录。

---

## 5. 文件改动白名单与禁用清单（File Scope: Allow / Deny）

- **允许修改（Allow）**：`src/cue_agent/` 下业务与门控模块（除 `metrics.py` 外）、`tests/test_utility_gate_and_oot.py`、`pyproject.toml`（仅限 `.venv` 内必要轻量科学计算依赖）、`docs/`、`README.md`、`README_CN.md`、`RESULTS.md`、`AI_HANDOFF/02_REPORT.md`，实验产物追加至 `outputs/` 新子目录并同步顶层验收产物。
- **严禁修改（Deny）**：`src/cue_agent/metrics.py`、`tests/test_cue_metrics.py`、`tests/test_cue_target_semantics.py`、`tests/test_cue_v0.py`、宿主机共享 `/home/user/anaconda3` 环境。

---

## 6. 实施自主权说明（Autonomous Execution Mandate）

执行端自主规划内部研发步骤，无需请示技术细节，只需确保交付物满足：
1. 清晰的端到端算法闭环（在线成本感知门控与经验复用有机统一，而非割裂的两套互不兼容脚本）；
2. 完整保留可离线一键复算的真实 API 回执与回测日志；
3. `README_CN.md`、`README.md` 与 `RESULTS.md` 以高水准产品发布会标准撰写：开门见山呈现问题、方法、主实验 4 组+核心消融 `Mean ± Std` 对比表、$\lambda$ 帕累托曲线图、DPO 轨迹产出及清晰诚实的适用边界（去除自贬式检讨废话，保留客观科学边界）。

---

## 7. 硬性验收标准与验证命令（Acceptance Criteria & Verification）

### 审阅官（AGY）终审逐条核对清单（缺一不可）
1. **旧测试零破坏**：原有 34 条测试未改动且全量 `pytest -q` 100% 通过。
2. **盲测主指标全面胜出**：在全新未污染的时间盲测集（$\ge 3$ 轮）上，`CUE-Agent` 的 `Macro OOT PR-AUC`、`Pooled OOT PR-AUC`、`Recall@1%FPR` **三项全部超越** `Deterministic Baseline`、`Base Agent`、`Naive RAG`，且平均每任务 Token 消耗较 `Naive RAG` **降低 $\ge 20\%$**。
3. **$\lambda$ 帕累托曲线达标**：`outputs/lambda_pareto.csv` 与 `docs/lambda_pareto.svg` 呈现 $\ge 3$ 个不同实测成本-性能阶梯点，覆盖率/Token 单调不增，且至少存在 1 个以上工作点在 `Macro OOT PR-AUC`、`Pooled OOT PR-AUC` 与 `Tokens` 上**同时帕累托支配 `Naive RAG`**。
4. **偏好方向验证通过**：同口径负对照下，`chosen` 经验实测显著优于 `rejected` 负对照。
5. **合规与安全**：零未来泄漏、零硬编码、零密钥泄露，离线复算逐字节一致。

### 验证命令
```sh
.venv/bin/python -m pytest -q
# 离线从真实保存回执完整复算主表、负对照、λ 帕累托曲线与 DPO 产物
.venv/bin/python -m cue_agent --verify-repro
```

### 交付回执要求
将最终实测主表、$\lambda$ 帕累托表、`chosen vs rejected` 对照数据、盲测集一次性锁定声明、验证命令真实终端输出及复现路径写入 `AI_HANDOFF/02_REPORT.md`。
