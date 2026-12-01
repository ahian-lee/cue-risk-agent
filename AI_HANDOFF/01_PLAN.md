# CUE-Agent 算法化与真实评测升级交接计划（01_PLAN）

## 1. 任务目标与核心意图（Goal & Intent）

- **核心算法目标**：摒弃繁琐的业务工程壳子与手搓 Agent 框架，直接复用现成 `pi-agent`（或轻量真实 LLM API）作为基础执行器，聚焦解决一个纯粹的 **Agent 记忆决策与成本-效果优化问题**——在真实时序交易风控特征迭代与 LightGBM 时间外（Out-of-Time, OOT）评测任务上，拟合反事实净效用 $\text{Utility}(x, m; \lambda) = \Delta R_{\text{OOT}}(x, m) - \lambda \cdot \text{Cost}(m)$ 并校准 `apply / reject / abstain` 决策阈值，实现给定 Token 预算下的 OOT 风控性能最大化，同时沉淀经客观 OOT 指标验证的 DPO 偏好轨迹数据。
- **输入输出契约**：
  - **输入**：真实公开时序欺诈交易数据集（按真实时间戳严格切分 `Train / Val / OOT Test`）、候选历史特征/调优经验库 $M$、真实 LLM API / `pi-agent` 调用接口、成本权重网格 $\lambda \in \Lambda$。
  - **输出**：① 4 组完整消融对照（含确定性脚本基线）在 $\ge 3$ 次独立重复运行下的 `Mean ± Std` 真实 OOT 指标（`PR-AUC`、`Recall@1%FPR`、Token 消耗、净效用）；② 扫描不同 $\lambda$ 生成的效果-成本帕累托曲线数据与图表（CSV + SVG/PNG）；③ 同起点成对轨迹导出的标准 DPO 偏好数据集 `outputs/dpo_trajectories.jsonl`。
- **执行职责划分**：
  - **主执行器（Codex Desktop / 主编码引擎）**：负责真实时序数据与 LightGBM OOT 评测核、$\text{Utility}(x,m;\lambda)$ 评分与阈值校准器、`pi-agent`/LLM 薄适配评估器及文档图表生成。
  - **辅助杂务器（`dsh` 等轻量执行器）**：负责多次重复实验批跑监控、旧测试回归检查、DPO JSONL schema 校验与 `AI_HANDOFF/02_REPORT.md` 汇总。

---

## 2. 执行环境与上下文边界（Environment & Context）

- **目标代码仓与运行底座**：
  - 代码仓：`ahian-lee/cue-agent` 工作副本。
  - 模型与框架底座：允许在 `pyproject.toml` 中增补 `lightgbm`（用于真实风控模型训练评测）及调用外部 `pi` CLI / 标准 OpenAI-compatible HTTP 接口所需的最小客户端；默认接口地址为 `OPENAI_BASE_URL=https://ark.cn-beijing.volces.com/api/coding/v3`，默认调用模型为 `CUE_MODEL=glm-5.3-flash`；API 凭证仅从环境变量 `OPENAI_API_KEY`（或已被 `.gitignore` 忽略的本地 `.env`）读取，**严禁在任何代码、测试、日志、Git 提交或报告中硬编码或复述 API Key**。
  - 输出目录：实验结果、曲线数据与 DPO 轨迹统一追加写入 `outputs/`（不覆盖已有归档文件）。
- **执行端必读上下文清单（仅限以下文件）**：
  1. `pyproject.toml`
  2. `src/cue_agent/metrics.py`（复用 `Decision`、`PairedOutcome`、`evaluate_policy` 成对增量与成本扣减核心算术）
  3. `src/cue_agent/selector.py`（在既有 `CUEv0` 连续增量回归、缺失值指示器与无泄漏分组切分之上升级参数化 $\lambda$ 阈值校准）
  4. `tests/test_cue_metrics.py`、`tests/test_cue_target_semantics.py`、`tests/test_cue_v0.py`（既有 34 项核心契约测试）

---

## 3. 第一性原理与奥卡姆剃刀约束（First Principles & Occam's Razor）

- **第一性原理（只对核心数学与物理信号建模）**：
  1. **真实 OOT 泛化是唯一真奖励**：风控特征与超参方案好不好，唯一判据是在严格晚于训练窗口的真实时间外测试集（OOT）上训练真实 `LightGBM` 得到的 $\Delta \text{PR-AUC}$ 与 $\Delta \text{Recall@FPR}$，一切仅靠验证集或文本裁判打分的信号均视为有偏代理。
  2. **记忆门控本质是带成本约束的反事实条件期望估计**：是否注入经验 $m$ 取决于条件净效用 $\mathbb{E}[\Delta R_{\text{OOT}} \mid x, m] - \lambda \cdot \text{Cost}(m)$ 的置信上下界，而非语义余弦相似度或裸 Prompt 让大模型拍脑袋自评。
  3. **成对反事实回放天然产出无偏偏好对**：同一任务上下文 $x$ 下分叉执行并经真实 OOT 指标差分检验的轨迹对 $(y^+, y^-)$，消除了题目难度混杂因子，是构造离线 DPO 训练数据的第一性原理来源。
- **奥卡姆剃刀约束（去工程化、重算法清晰度）**：
  - **不造 Agent 运行时轮子**：Agent 循环直接调用 `pi-agent` 或不超过 60 行的极薄 Tool-Calling 请求封装，不写复杂的会话管理器、权限钩子或伪造的业务审批表。
  - **保持 4 文件极简结构**：每个新增文件聚焦单一算法职责，代码短小精悍（单文件 $\le 220$ 行），核心公式与矩阵维度一目了然，确保项目负责人在 15 分钟内完全掌握。

---

## 4. 反过度工程与反防御性编程禁令（Hard Prohibitions）

- **严禁假数据与硬编码指标（最高红线）**：`risk_sandbox.py` 必须加载真实公开时序交易数据（如 IEEE-CIS Fraud Detection 时序切片或 OpenML `creditcard` 284,807 笔真实秒级时序信用卡交易流）并运行真实 `lightgbm.LGBMClassifier` 训练与预测；**严禁硬编码 mock AUC/Recall、严禁手写预设涨分字典充当模型输出**。
- **严禁纯规则或裸 Prompt 冒充门控算法**：`apply / reject / abstain` 必须由拟合 $\text{Utility}(x, m; \lambda)$ 的统计评分器与校准阈值驱动，不得退化为 `if/else` 字符串匹配或直接问 LLM“要不要用这条经验”。
- **严禁静默吞异常与填零掩盖缺失**：特征缺失 `None`/`NaN` 与观测值 `0` 必须保持区分；LLM API 限流、超时或数据文件缺失必须显式报错或标记 `UNKNOWN`，不得静默降级为假成功数字，不得留 `TODO` 占位。

---

## 5. 文件改动白名单与禁用清单（File Scope: Allow / Deny）

### 允许创建或修改（Allow）
- `pyproject.toml`：仅允许按需增加 `lightgbm`（及必要的数据读取轻量依赖如 `pandas` / `openai`），保持精简。
- `src/cue_agent/risk_sandbox.py`（新建）：真实时序风控数据集加载与严格时间切分（`Train -> Val -> OOT Test`）、结构化特征算子安全执行（时序聚合窗、交叉比率、缺失指示）、真实 `LightGBM` 训练与 OOT 指标计算。
- `src/cue_agent/verifier.py`（新建）：极简物理核验器——校验特征算子是否违背因果时间窗（禁止使用 $> t$ 的未来交易统计）及实验结果是否绑定真实 LightGBM 运行记录，输出干净无泄漏的 $R_{\text{OOT}}$（违规记明确惩罚，`UNKNOWN` 不填零）。
- `src/cue_agent/memory.py`（新建）：结构化风控经验库（仅准入 OOT 核验有效经验）与**参数化效用门控器 `UtilityGate`**——封装任务-经验对特征提取 $\phi(x, m)$，调用校准后的效用模型输出在给定 $\lambda$ 下的 `apply / reject / abstain` 决策，并内置 `sweep_lambda_curve()` 扫描不同成本惩罚 $\lambda$ 生成效果-成本曲线。
- `src/cue_agent/selector.py`（算法升级）：保留既有 `CUEv0` 全部接口兼容旧测试；新增支持连续特征扩展与参数化成本系数 $\lambda$ 的净效用评分及置信区间/双阈值校准方法（基于校准集残差或分层置信界给出 $[L_\alpha(x,m;\lambda), U_\alpha(x,m;\lambda)]$）。
- `src/cue_agent/copilot_eval.py`（新建）：薄封装 `pi-agent` / 真实 LLM API 执行器，实现 **4 组完整消融 $\times \ge 3$ 次重复实验**流水线，汇总 `Mean ± Std` 指标表、导出 $\lambda$ 权衡曲线至 `outputs/`，并将真实分叉对比轨迹导出为 `outputs/dpo_trajectories.jsonl`。
- `src/cue_agent/__init__.py`、`src/cue_agent/__main__.py`（更新）：提供 CLI 入口支持运行消融评测、扫描 $\lambda$ 曲线与导出 DPO 数据。
- `tests/test_utility_gate_and_oot.py`（新建）：验证真实 LightGBM OOT 切分单调时间戳无交叠、穿越特征拦截、$\lambda$ 增大时 `apply` 覆盖率单调不增性质及 DPO JSONL 格式完备性。
- `README_CN.md`、`README.md`、`RESULTS.md`（更新）：聚焦问题数学定义、4 组消融实测表（`Mean ± Std`）、$\lambda$ 效果-成本帕累托曲线与 DPO 数据飞轮闭环。

### 严禁修改（Deny / Non-Goals）
- `src/cue_agent/metrics.py`：严禁破坏既有评估函数签名与返回字段。
- `tests/test_cue_metrics.py`、`tests/test_cue_target_semantics.py`、`tests/test_cue_v0.py`：既有 34 条单元测试禁止删改弱化。

---

## 6. 分步实施计划（Step-by-Step Execution Plan）

### 步骤 1：真实时序交易数据与 LightGBM OOT 评测核（`risk_sandbox.py` + `verifier.py`）
- **数据契约**：支持读取本地真实时序风控数据（如 `IEEE-CIS` 交易表）或自动拉取并缓存公开真实时序信用卡欺诈数据（OpenML `creditcard`，按真实秒级 `Time` 排序），严格按时间先后切分为 `Train (60%) / Val (20%) / OOT Test (20%)`，并按不同时间切片/子客群采样构造标准风控特征迭代任务集 $\{x_i\}$（Agent 在决策阶段仅可见 `Train` 与 `Val` 反馈，`OOT Test` 仅在最终客观核算 $\Delta R_{\text{OOT}}$ 时单次盲测读取）。
- **模型与核验契约**：
  - `evaluate_feature_plan(plan, split_bundle) -> BacktestRecord`：在真实数据上执行声明式特征算子（历史时间窗聚合、金额偏离度、交互项、显式缺失指示列）与 `LGBMClassifier` 超参训练，返回真实的 `val_pr_auc`, `oot_pr_auc`, `oot_recall_at_1pct_fpr`, `elapsed_ms`。
  - `verifier.audit_plan_and_outcome(plan, record)`：检查算子时间窗偏移量是否严格 $\le 0$（防未来信息泄漏）；若发生穿越泄漏，直接标记 `LEAKED` 并拒绝采纳其虚高指标入库。

### 步骤 2：基于 $\text{Utility}(x, m; \lambda)$ 拟合的门控与 $\lambda$ 帕累托校准器（`selector.py` + `memory.py`）
- **特征映射 $\phi(x, m)$**：联合提取当前数据切片统计特征（样本量、正例率、特征缺失率、基线验证集 PR-AUC 饱和度）与候选经验 $m$ 的匹配特征（覆盖算子重合度、历史平均验证增益、经验 Token 长度 $C(m)$）。
- **效用拟合与校准门控**：
  - 在成对开发集上拟合增量收益预测器 $\widehat{\Delta R}(x, m)$，并在独立校准集上校准给定显著性水平 $\alpha$ 与成本系数 $\lambda$ 下的净效用区间：
    $$[L_\alpha(x, m; \lambda), U_\alpha(x, m; \lambda)] = [\widehat{\Delta R}(x, m) - q_\alpha(x, m) - \lambda C(m),\; \widehat{\Delta R}(x, m) + q_\alpha(x, m) - \lambda C(m)]$$
  - 决策准则：$L_\alpha > 0 \rightarrow \text{apply}$；$U_\alpha < 0 \rightarrow \text{reject}$；$L_\alpha \le 0 \le U_\alpha$ 或遇未见缺失分布 $\rightarrow \text{abstain}$。
  - `sweep_lambda_curve(eval_pairs, lambdas)`：遍历一组从零成本惩罚到高成本惩罚的 $\lambda$ 序列，计算每个 $\lambda$ 下的 `apply_coverage`、平均消耗 Token 数、`OOT PR-AUC` 均值与净效用，输出曲线 CSV 与可视化图。

### 步骤 3：4 组规范化消融（$\ge 3$ 次重复）与 DPO 偏好轨迹导出（`copilot_eval.py`）
- **接入 `pi-agent` / 真实 LLM API**：提供统一薄调用接口驱动真实模型读取任务切片摘要（及门控放行的经验 $m$），输出结构化特征与 LightGBM 调优方案。
- **固定运行以下 4 组完整消融，每组至少独立重复运行 $R \ge 3$ 次（不同随机种子/采样轮次），统计 `Mean ± Std`**：
  1. `1_Deterministic_Baseline`：不调 LLM（0 Token），直接执行预置标准统计特征 + 默认 `LightGBM` 参数脚本，确立硬基线；
  2. `2_Base_Agent`：调用 `pi-agent` / LLM API 自主提出特征与参数，不注入任何历史经验库；
  3. `3_Naive_RAG_Agent`：对每个任务无条件注入余弦/词频最相似的 Top-$k$ 历史经验（不经未核验过滤与净效用门控）；
  4. `4_CUE_Agent`：仅准入经 `verifier` OOT 核验无泄漏的经验，并经校准后的 $\text{Utility}(x, m; \lambda^*)$ 门控决定 `apply / reject / abstain`。
- **导出 DPO 偏好轨迹 JSONL（`outputs/dpo_trajectories.jsonl`）**：
  - 对同一起点任务 $x$ 下真实执行的不同轨迹（如注入有效经验轨迹 vs 无经验/负迁移轨迹），筛选均通过无泄漏核验且真实 OOT 净收益差 $|\Delta \text{Utility}| \ge \eta$ 的成对样本，每行按标准 DPO schema 落盘：
    `{"task_id": ..., "prompt": ..., "chosen": ..., "rejected": ..., "chosen_oot_pr_auc": ..., "rejected_oot_pr_auc": ..., "token_cost_diff": ..., "net_utility_margin": ...}`。

---

## 7. 硬性验收标准与验证命令（Acceptance Criteria & Verification）

### 必须全部通过的验收项
1. **零假数据验证**：全局搜索确认无任何硬编码 AUC/Recall 常量表，`risk_sandbox.py` 确实调用 `lightgbm` 在真实时序切分数据上完成训练与 OOT 预测。
2. **旧契约零回归**：原有 34 条单元测试原样 100% 通过。
3. **算法性质与实验规范达标**：
   - $\lambda$ 扫描曲线验证单调性：随成本权重 $\lambda$ 递增，`apply` 比例与总 Token 开销单调不增；存在显著优于 `Naive_RAG_Agent`（更少 Token、更高或持平 OOT PR-AUC）的帕累托工作点；
   - `copilot_eval.py` 完整产出 **4 组消融 $\times \ge 3$ 次重复运行** 的 `Mean ± Std` 对比表；
   - `outputs/dpo_trajectories.jsonl` 非空、每行合法 JSON，且每一行的 `chosen_oot_pr_auc` 均由真实回测记录背书且无时间泄漏。
4. **安全红线**：代码仓与 `02_REPORT.md` 中零密钥泄露。

### 验证命令
```powershell
# 1. 安装依赖并运行全量单元测试（既有 34 条 + 新增 OOT/UtilityGate 测试）
python -m pip install -e ".[dev]"
python -m pytest -q

# 2. 运行真实 LightGBM OOT 下的 4 组消融 × 3 次重复评测、λ 曲线扫描与 DPO 轨迹导出
python -m cue_agent --runs 3 --export-dpo outputs/dpo_trajectories.jsonl --curve-out outputs/lambda_pareto.csv

# 3. 校验产物存在性与非空性
Get-Item outputs/lambda_pareto.csv, outputs/dpo_trajectories.jsonl | Select-Object Name, Length
git status --short
```

### 交付回执要求
执行端完工后，将改动文件及行数清单、真实数据集样本规模与时间切分统计、4 组消融 3 次重复的 `Mean ± Std` 完整实测表、$\lambda$ 帕累托曲线关键点数据、DPO 轨迹条数及终端真实执行日志写入 `AI_HANDOFF/02_REPORT.md`。
