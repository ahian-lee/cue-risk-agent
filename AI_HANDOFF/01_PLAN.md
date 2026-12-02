# CUE-Agent 第五轮终极加固军令状（01_PLAN · V5 Solidification Mandate）

## 1. 任务目标与核心意图（Goal & Intent）

- **核心商业与科学拷问**：第四轮虽然打赢了 `Naive RAG`，但在 $\lambda$ 曲线上暴露出一个关键短板——完全不调大模型的零成本本地集成（`0.8373` Pooled AP）反而略高于调了 25% 大模型的路径（`0.8341`），原因是搜索空间被锁死在 12 个静态编号内，抹杀了大模型在分布漂移下合成新特征的独特价值。本轮唯一目标是**用一批全新的时间留出数据，正面击败「纯本地集成」与「简单规则路由」，无可辩驳地证明“这里为什么需要大模型”以及“它改善了哪个真实事前阈值下的风控业务决策”**。
- **核心结果契约（开跑盲测前事先写死，必须全部达成，不达标不交差）**：
  1. **打赢纯本地集成（证明 LLM 真有不可替代增量）**：在**此前从未用于前四轮调参的全新时间留出集**（须同时包含平稳窗口与高分歧/分布明显漂移窗口，并单列该高分歧/漂移子集表现）上，`CUE-Router` 的整体与漂移窗口 **OOT AP** 及**事前验证集锁定阈值下的业务拦截指标（固定目标误报率预算下的真实欺诈召回率 / 净拦截收益）**必须**严格高于 `Pure Local Ensemble`（0 API 请求）**。
  2. **打赢简单规则路由与全量调用（证明 CUE 学习路由真有效）**：在同一批任务上正面对比 **`Pure Local Ensemble`**、**`Simple Rule Router`（按模型分歧度或特征分布漂移阈值的手写规则路由）**、**`Always-LLM / Naive RAG`** 与 **`CUE-Router`**；在相同或更少的实际 API 请求数下，`CUE-Router` 的 AP 与事前阈值拦截表现必须**严格优于 `Simple Rule Router`**，且相对 `Always-LLM` 削减 **50% 以上实际物理 HTTP 请求数与线上端到端等待延迟**。
  3. **真实在线运行入口与超时无损回退（物理回执证明）**：在线推理入口必须真正做到**路由跳过时发起 `0` 次物理网络请求**（毫秒级本地返回），并在超时/故障演练下 **100% 无报错自动回退到本地集成评分**。
- **职责边界**：
  - **战略规划与终审验收官（AGY）**：锁死上述事前胜出标准、对照基线与反作弊红线，不干预具体算法与工程过程，仅对最终证据做严审。
  - **主执行引擎（Codex `GPT-6.2-Astra medium`）**：全权自主选择全新的公开真实时序留出数据（或扩展未触碰过的链上/交易时间段）、自主设计开放组合特征算子 DSL 与漂移诊断上下文、自主迭代路由与验证守门策略，在开发区闭环达标后再对全新留出集执行唯一一次正式评估。

---

## 2. 执行环境与上下文边界（Environment & Context）

- **执行位置**：`4090-dilab:/home/user/projects/cue-risk-agent`（独立虚拟环境 `.venv`，绑定私有仓库 `ahian-lee/cue-risk-agent`）。
- **模型接口**：通过本地已忽略的 `.env` 调用真实 `glm-5.3-flash`（`https://ark.cn-beijing.volces.com/api/coding/v3`），按真实物理请求数、服务端 `usage.total_tokens` 与墙钟延迟（ms）记账；**严禁在任何代码、日志、Git 提交或报告中暴露 API Key**。
- **必读上下文**：`AI_HANDOFF/02_REPORT.md`（审视第四轮 `0 Token` 本地集成反超付费路径的根因）、`src/cue_agent/metrics.py` 及 `tests/test_cue_*.py`（保持基础契约兼容）。

---

## 3. 第一性原理与奥卡姆剃刀约束（First Principles & Occam's Razor）

- **打破静态小编号猜测**：只要候选空间只有十几个固定编号，本地穷举永远强于调 LLM。必须赋予 LLM 面对近期分布变化与模型分歧时的真实建模自由度（例如基于近期漂移统计在组合特征算子/交互/时间窗与正则参数空间中定向生成本地冻结池未包含的适配方案，并经近期验证窗守门融入）。
- **事前部署阈值第一性原理**：生产风控不能事后看测试集 ROC 选阈值。所有策略的告警拦截阈值必须**仅由当前窗口之前的历史验证集按目标误报率（如 1% FPR）提前锁定**，再在未来盲测窗口上实测真实的误报率（Realized FPR）、召回率（Realized Recall）与捕获正例数。
- **代码精炼可读**：保持模块职责清晰，避免过度抽象。

---

## 4. 反过度工程与反造假红线（Hard Prohibitions）

- **严禁造假与偷看盲测**：严禁硬编码指标、严禁人工合成假交易充当真实留出集、严禁事后用测试集标签调拦截阈值或路由超参、严禁未来时间穿越泄漏。
- **严禁“先全量发请求再事后假装没调”冒充在线入口**：除了用于绘制离线反事实曲线的专用诊断模式外，正式在线运行入口（Online Runner）在路由决定跳过时必须**物理上不发起任何 HTTP 调用**，实测记录真实 API 请求次数与端到端延迟。
- **严禁未达标交差**：若开发区验证发现调 GLM 依然赢不了 `Pure Local Ensemble` 或赢不了 `Simple Rule Router`，必须在开发区继续诊断并改进特征生成空间、提示诊断信息或路由模型，达标前不开启新盲测、不交差。

---

## 5. 文件改动白名单与禁用清单（File Scope: Allow / Deny）

- **允许修改（Allow）**：`src/cue_agent/` 下相关模块（除 `metrics.py` 外）、`tests/` 下新增或更新在线路由/跳过零请求/超时回退测试、`docs/`、`README.md`、`README_CN.md`、`RESULTS.md`、`AI_HANDOFF/02_REPORT.md`，新实验回执与结果写入 `outputs/` 全新子目录并同步更新顶层展示图表。
- **严禁修改（Deny）**：`src/cue_agent/metrics.py`、`tests/test_cue_metrics.py`、`tests/test_cue_target_semantics.py`、`tests/test_cue_v0.py`、宿主机共享 `/home/user/anaconda3` 环境。

---

## 6. 交付要求与展示标准（Deliverables & Showcase Standard）

1. **事前协议锁死**：在开启全新时间留出集前，先将冻结的“GLM 值得调用的胜出判据”、`Simple Rule Router` 规则定义、`CUE-Router` 参数及事前阈值规则写入协议文件落盘。
2. **主对比表与分场景切片表**：
   - 全盲测窗口总表 + **「高分歧 / 近期分布明显变化窗口」专项切片表**，同台展示 `Pure Local Ensemble`、`Simple Rule Router`、`Always-LLM (Naive RAG)`、`CUE-Router`（≥3 轮独立运行 `Mean ± Std`）的：**Pooled/Macro AP、事前固定阈值下的实测误报率与召回率、实际物理 API 请求数、平均 Tokens、端到端墙钟延迟（ms）**；
   - 在线超时注入测试结果：验证请求超时自动回退本地评分且零请求跳过窗口严格 0 网络访问。
3. **发布会级文档**：`README_CN.md`、`README.md` 与 `RESULTS.md` 直接按对外展示终稿撰写（开门见山呈现最强业务与算法结论、完整对比表与客观适用边界，不写内部工单检讨抬头）。

---

## 7. 硬性验收标准与验证命令（Acceptance Criteria & Verification）

### 审阅官（AGY）终审清单（必须全部通过）
1. **旧测试与全量测试 100% 通过**：原有 34 条测试未改动，新增在线零请求跳过与超时回退测试全部通过。
2. **正面击败纯本地集成与简单规则路由**：在全新独立时间盲测集（含总体及高分歧/漂移窗口切片）上，`CUE-Router` 的 OOT AP 与事前锁定阈值拦截指标**同时跑赢 `Pure Local Ensemble` 与 `Simple Rule Router`**，彻底确立调用大模型的正向业务净价值。
3. **真实在线省流与低延迟**：在线运行记录证明路由跳过窗口物理 API 请求数为 `0`，相对 `Always-LLM` 实际请求数降低 $\ge 50\%$，超时故障注入 100% 平滑回退本地评分。
4. **一键复核与零泄露**：支持 `.venv/bin/python -m cue_agent --verify-repro` 复算全部已发布表格与图表，全仓零 API Key 泄露。

### 验证命令
```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m cue_agent --verify-repro
```

### 交付回执要求
将事前注册判据、全新留出集总体表与漂移窗口切片表、事前固定阈值误报/召回表、实际 API 请求与延迟统计、超时回退验证日志及复现命令完整写入 `AI_HANDOFF/02_REPORT.md`。
