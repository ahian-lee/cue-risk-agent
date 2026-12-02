# 本地预训练模型能识别洗售吗？

这次让模型直接读一笔交易发生时可见的九个数字，输出“像洗售”的分数。金融标签用于检验分数以及用历史正常样本设告警线。上一轮 GLM 和 DeepSeek 的任务是按窗口改检测方案，两轮的调用单位不同。

## 同批实测结果

| 逐笔判别方式 | 排序 AP ↑ | 命中 / 误报 | 单笔 P50 / P99（毫秒） |
|---|---:|---:|---:|
| Laya Multilingual INT8，CPU | 0.2412 | 1 / 5 | 69.8 / 76.7 |
| Qwen3-4B，A/B | 0.1982 | 0 / 2 | 73.7 / 88.8 |
| AnyJev L0 + 同一 Qwen3-4B | 0.1829 | 1 / 4 | 88.0 / 127.4 |
| Qwen3.8-27B，A/B | 0.2079 | 3 / 3 | 619.4 / 647.7 |
| 既有九特征小网络，CPU | 0.2081 | 1 / 2 | 0.0021 / 0.0022 |
| 既有双 LightGBM，CPU | 0.2568 | 3 / 3 | 0.0291 / 0.0355 |

全给同一个分数时，AP 为样本正例比例 0.1855。模型各自的告警线来自更早的 512 笔，目标误报率为 1%。因此在后续 512 笔中，各组告警总数可以不同。阈值、Brier 和全精度数字可在[汇总 CSV](../results/v7_pretrained/summary.csv) 复核。

Laya 的排序在这四种预训练方案里最好，但 512 笔的平均分为 99.1%，真实正例只有 18.6%。把原始分数作为洗售发生概率会严重高估风险。Qwen3.8-27B 和原有双 LightGBM 都抓到 3 笔、误报 3 笔，双 LightGBM 排序更好，单笔打分更快。AnyJev 在同一 4B 底座上换用 Noul 提示和 L0 判别，1,024 个样本共做 2,054 次真实模型读取（首笔含 6 次空内容探针）。其 AP 比直接 A/B 低 0.0153，P99 多 38.6 毫秒。当前开发结果支持保留原有逐笔主路径。

初版 4B 试跑读取两个候选，AP 为 0.1959、命中 0 笔、误报 4 笔。27B 在首笔就暴露出两个候选的总概率略小于 1。正式对照固定读取最多 64 个候选，按 A、B 两个分数之和归一，重新跑完两个模型。表中统一采用正式实现。小样本、一次时间切片实验，命中笔数的差异不足以单独证明未来效果。

## 模型从哪里来

| 路线 | 本项目的接法 |
|---|---|
| Laya Multilingual | 作者的 mmBERT 多语言编码器和判别头，采用社区 INT8 ONNX 转换，在 CPU 四线程运行。按模型要求构造两个选项，一次前向取“是”的分数。 [原始权重](https://huggingface.co/convaiinnovations/laya-multilingual) · [转换来源](https://huggingface.co/Perfica-Dev/laya-multilingual-base-onnx) |
| Qwen3-4B、Qwen3.8-27B | 本机已有的两份 4-bit GGUF，使用各自聊天模板关闭思考，只允许回答 A 或 B。读取两个候选的相对概率。 [4B 模型卡](https://huggingface.co/Qwen/Qwen3-4B) · [27B 模型卡](https://huggingface.co/Qwen/Qwen3.8-27B) |
| AnyJev | 使用发布包 0.3.0 的 L0 Noul 算法。底座是同一个 Qwen3-4B。按两种顺序问是/否，按真实词表分数合并，用无内容探针校正模型固有的选项偏好。无需训练。 [作者仓库](https://github.com/nokia-applied-research/AnyJev) |
| Kev-0.8B | 已提供本地 System One 协议入口，对接作者服务的默认地址和模型名。该权重基于 Qwen3.5-0.8B，包含发布的 LoRA 和指针判别头。本轮未运行 Kev 权重。 [作者模型卡和服务命令](https://huggingface.co/jaredpalmer/kev-0.8b) |
| SemIf-OpenJev | 将开放模型用于本地语义条件判断，作者提供 3090 的运行说明。本轮核对了项目，未运行。 [作者仓库](https://github.com/TheoLeeCJ/SemIf-OpenJev) |
| TypeSafe Jev | 托管入口使用专属环境变量 `TYPESAFE_API_KEY` 和官方固定域名，已按请求/响应契约测试。本机缺少该服务凭证，无实网成绩。 [官方 Noul 接口](https://docs.typesafe.ai/primitives/noul) |

## 比较口径

只读取 Mt. Gox 开发文件。在较早的八窗中每窗随机抽 64 笔校准，每个模型用其中正常交易的第 99 百分位设定阈值。再在随后的八窗中各抽 64 笔评估，所有模型使用相同的 512 笔，包含 95 个标注正例。抽取只用行号与固定随机种子，评分只用交易当下及更早已结束秒的信息，模型看不到标签。V6 的小神经网络使用同样九个特征，保留原始数值精度。现有双 LightGBM 使用更丰富的历史特征，是业务系统对照。封存的 48,239 笔未参与本轮。

延迟为单笔暖服务，从已准备好的特征到返回分数，包含分词、序列化以及本机服务通信（如有），排除模型加载、远程特征读取和支付链路。GPU 为 RTX 4090。一次顺序回放，机器负载、批量大小与硬件都会改变延迟。每窗等量抽样，结果代表这个样本，不能直接外推每日复核量。

## 本机复现

从项目根目录运行。选择新的输出路径以保留已有回执。Laya 和 AnyJev 依赖按需安装，模型与原始逐笔输出在本地忽略目录。

```bash
/home/user/projects/cue-risk-agent/.venv/bin/python -m pip install -e '.[laya,anyjev]'
.venv/bin/hf download Perfica-Dev/laya-multilingual-base-onnx \
  --revision 128871e7d3167d4d091af0cbfa7ed62e17433d0a --local-dir data/laya-multilingual-int8
.venv/bin/python -m cue_agent.pretrained --provider laya --output outputs/replay_laya
```

Qwen 用 llama.cpp 的本机服务。在一个终端加载待测 GGUF，在另一个终端运行判别。测试 27B 时将权重文件与别名同时改成对应版本。

```bash
source ~/llama.cpp-setup/setup_env.sh
~/llama.cpp-setup/llama.cpp/build/bin/llama-server -m ~/models/Qwen3-4B-Q4_K_M.gguf \
  -ngl 99 -c 2048 -np 1 -t 4 --host 127.0.0.1 --port 18293 --alias Qwen3-4B --jinja
```

```bash
.venv/bin/python -m cue_agent.pretrained --provider qwen --model Qwen3-4B --output outputs/replay_qwen
.venv/bin/python -m cue_agent.pretrained --provider anyjev --model Qwen3-4B --output outputs/replay_anyjev
```

Kev 服务就绪后用 `--provider kev --server http://127.0.0.1:8008`。对已配置专用凭证的官方 Jev，直接调用 `cue_agent.pretrained.jev_score(observation)` 可只评分一笔。批量入口 `--provider jev` 默认对 1,024 笔分别发出一次网络请求。

将每个评分目录的逐笔回执对齐，重跑两组原有本地模型后，可生成同口径的分数和延迟表。默认读取 V6 已保存的小网络权重。LightGBM 的训练使用最早的 57,883 笔交易。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/compare_pretrained.py \
  outputs/v7_pretrained/{laya,qwen4b_ab,anyjev4b,qwen38_ab} --output outputs/replay_summary.csv
```

## Qwen3-4B 的 SFT 训练与对照

SFT 是给模型看带标准答案的历史例子。这里让 Qwen 学会读交易的九个数字，然后选择 A（洗售）或 B（普通）。从早期训练时段抽取 4,096 笔，其中 730 笔为洗售。紧随其后取 512 笔验证，其中 118 笔为洗售。这两个时段都早于告警线校准和效果评估。以前的 DPO 轨迹表示建模方案之间的偏好，与逐笔交易标签含义不同。

```bash
.venv/bin/python -m cue_agent.pretrained --provider sft-data --output outputs/replay_sft
/home/user/projects/cue-risk-agent/.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
/home/user/projects/cue-risk-agent/.venv/bin/python -m pip install transformers==4.57.6 peft==0.17.1 accelerate==1.10.1 bitsandbytes==0.46.1
model="$PWD/data/qwen3-4b-hf"
.venv/bin/python scripts/sft_trade_qwen.py --model "$model" --data outputs/replay_sft --output outputs/qwen_sft_trial
.venv/bin/python scripts/evaluate_trade_sft.py --model "$model" \
  --adapter outputs/qwen_sft_trial/adapter --output outputs/qwen_sft_eval
```

本机已有的训练权重位于 `data/qwen3-4b-hf`，对应 Qwen3-4B 修订版本 `1cfa9a7208912126459214e8b04321603b3df60c`。三份权重分片均已与发布方校验一致。以 NF4 加载，q/k/v/o 四种投影加 rank 8 的 LoRA，alpha 16，初始学习率 0.0001，训练 1 轮。单批 8 笔，累积两批后更新。5,898,240 个参数参与训练，占含适配器总参数的 0.1464%。每笔仅监督最后一个 A/B 答案，在其前一个位置预测下一个 token。

评估适配器时，加载同一底座和适配器，用相同聊天模板读取相同 A/B token 的分数。在相同推理后端先重测原版，再测适配版，分别从历史校准段设阈值，在相同后续交易上比较排序 AP、抓中几笔、误报几笔和尾部延迟。反复据此选择模型会把这批开发交易变成调参数据，最终结论需要新的时间留出。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-4B) · [PEFT 量化微调说明](https://huggingface.co/docs/peft/en/developer_guides/quantization)

## V8 单轮微调实测

SFT 将平均风险分从 98% 拉回 19%，接近实际洗售率 18.6%。在 FP32 读分的逐笔回放中，微调版找回一笔原版漏掉的洗售，同时漏掉原版抓到的另一笔。两者均抓到 1 笔、误报 3 笔。给五个复核名额时，命中从 2 笔降至 1 笔。本次结果支持继续使用现有双 LightGBM 负责逐笔评分。

同一张 RTX 4090 完成 256 次更新，耗时 329.4 秒（含验证）。训练损失 0.4977，在紧随其后的 512 笔验证交易上损失 0.5476。使用最后一步保存的适配器，未按后续评估结果挑选训练轮次。权重文件在本机 `outputs/v8_qwen_sft/training/adapter/adapter_model.safetensors`。

| 最后一步的读分精度 | 模型 | AP ↑ | 平均分 | Brier ↓ | 命中 / 误报 | 前五名命中 | P99 毫秒 |
|---|---|---:|---:|---:|---:|---:|---:|
| 默认 BF16 | 原版 | 0.1899 | 98.0% | 0.7827 | 1 / 3 | 1 | 72.4 |
| 默认 BF16 | SFT | 0.2069 | 19.0% | 0.1505 | 0 / 2 | 1 | 76.0 |
| A/B 投影 FP32 | 原版 | 0.2044 | 98.0% | 0.7830 | 1 / 3 | 2 | 69.2 |
| A/B 投影 FP32 | SFT | 0.2090 | 19.0% | 0.1507 | 1 / 3 | 1 | 72.8 |

每组均在 512 笔历史交易的正常样本上按 1% 目标误报率设阈值，再逐笔判断同一批后续的 512 笔，有 95 笔洗售。前五名是另一种口径，代表五个固定复核名额，同分按到达顺序。两个 Qwen 在同一 NF4/Transformers 后端交替先后评分，P99 从已准备好的交易状态开始，包含分词和模型计算。另行重新加载未附加适配器的底座，前八笔校准样本与关闭适配器的默认读分逐项一致。V7 中 llama.cpp/GGUF 的 Qwen 成绩属于另一套推理实现。

默认 BF16 读分时，微调版在 512 笔校准交易里仅输出 5 种分数。针对这个并列问题，保留模型及提示词，只用 FP32 做最后两行词表权重的投影，得到 510 种分数。这是校准阶段增加的敏感性分析，两种结果均保留。以完整时间窗为单位做 2,000 次配对重抽样，SFT 减原版的 AP 差异在默认精度下为 +0.0170，95% 区间 [-0.0098, +0.0350]。FP32 投影为 +0.0046，区间 [-0.0515, +0.0604]。共八个评估窗且本轮只训练一次，区间不包含训练随机性。

历史校准段洗售率为 18.36%，将该常数给每笔交易，Brier 为 0.1511。SFT 的平均分靠近真实比例（18.55%），仍需结合排序和命中数判断能否找到具体交易。原有双 LightGBM 在完全相同的评估行上 AP 为 0.2568，命中 3 笔、误报 3 笔，前五名命中 2 笔。[训练与评估汇总](../results/v8_qwen_sft/comparison.json) · [本地模型对照](../results/v7_pretrained/summary.csv)

复现默认读分使用上面的评估命令。复现 FP32 投影时加 `--readout fp32-ab` 并指定另一个新输出目录。两个目录都保留每笔真实标签、两个分数、各自用时和历史阈值。此次未读取封存数据。
