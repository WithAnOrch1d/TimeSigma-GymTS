<div align="center">

# TimeSigma

**面向时序异常检测的可审计研究智能体**<br>
**An Auditable Research Agent for Time-Series Anomaly Detection**

[![Python](https://img.shields.io/badge/Python-3.12-3776ab)](https://www.python.org/)
[![Node](https://img.shields.io/badge/Node.js-%E2%89%A522.19-339933)](https://nodejs.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c)](https://pytorch.org/)
[![EasyTSAD](https://img.shields.io/badge/EasyTSAD-e7be923-2ea44f)](https://github.com/CSTCloudOps/EasyTSAD)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

<p><b>简体中文</b> | <a href="README.en.md">English</a></p>

</div>

本仓库是 TimeSigma 的 GymTS 交接版本：提供 Core12 检测器的完整执行链、历史科学与研究证据资产，以及可复现的研究、三 Schema 交付和排行榜入口。

## 项目介绍

时序异常检测（TSAD）没有普遍最优的检测器。同一段序列上，算法、预处理、差分阶数、窗口和超参数组合的差异往往大于算法本身。人工调参依赖目标标签，而自动选型又容易把历史数据集上的经验错误迁移到新曲线。

TimeSigma 把完整 Pipeline 的选择做成一个**可审计的研究 Agent**：

1. 在非目标数据集上，Agent 读取历史 Evidence 和曲线 Profile，提出单个语义维度的假设；系统执行实验，EasyTSAD 给出官方指标，实验记录为新的 ResearchStep。
2. 在目标数据集上，Agent 只读取冻结的只读 Memory 和 train 段信息，**一次性规划**全部 Planning Unit 的 Pipeline；计划全部封闭后才允许执行检测器。
3. 全部分数冻结后才交给 EasyTSAD 官方 Evaluator；目标结果不回流 Memory，不重新规划。

整个过程不向 LLM 暴露测试标签；任何历史结论、配置和指标都能追溯到具体 Evidence、Artifact 和冻结源码。TimeSigma 的目标不是再提出一个检测器，而是研究**有限历史经验如何转化为可靠的一次性 Pipeline 决策**。

| 维度 | 内容 |
|---|---|
| 检测器 | 12 个 EasyTSAD 原生方法（Core12） |
| 训练 Schema | `naive`、`all_in_one`、`zero_shot`；NAIVE 支持 12 个方法，共享 Schema 支持 10 个 |
| 目标数据 | AIOPS（29 条曲线；ZERO_SHOT 为 15 训练 / 14 留出） |
| 历史数据 | NAB、NEK、TODS、UCR、WSD、Yahoo |
| 研究资产 | 9,561 条 ComponentEvidence、407 条 ResearchStepEvidence |
| 指标 | EasyTSAD 官方八项指标；默认目标为 point-wise F1 PA |

## 系统结构

<p align="center">
<img src="docs/assets/architecture.svg" width="820" alt="TimeSigma 三层系统结构"><br>
<sub>图 1：Pi、TimeSigma 与 EasyTSAD 的三层分工</sub>
</p>

Pi 负责通用 Agent 能力；TimeSigma 负责任务语义、证据和策略约束；EasyTSAD 是唯一的训练与评价底座。TimeSigma 不直接读取测试标签，所有展示与排行榜均由 Evidence 派生。具体模型、字段和不变量见 [docs/architecture.md](docs/architecture.md)。

### 研究流程

两条路径共享同一套三层结构：上方是受控的非 AIOPS 开发研究闭环，下方是 AIOPS 一次性规划与统一评价。

<p align="center">
<img src="docs/assets/workflow-development.svg" width="900" alt="TimeSigma Workflow：非 AIOPS 开发研究"><br>
<sub>图 2：非 AIOPS 开发研究闭环</sub>
</p>

<p align="center">
<img src="docs/assets/workflow-aiops.svg" width="900" alt="TimeSigma Workflow：AIOPS 正式交付"><br>
<sub>图 3：AIOPS 一次性规划与统一评价</sub>
</p>

## 核心设计

**两类证据，职责分开。** ComponentEvidence 是一次完整 Pipeline 的实际执行结果（冻结配置、Artifact、分数、官方指标）；ResearchStepEvidence 是一次受控研究转移（baseline → candidate、假设、诊断和决策）。历史解释保留原样，只作为当时的假设，不等同于因果结论。

**受控单维度变更。** 新 ResearchStep 只有一个实际变化的语义维度：`algorithm`、`preprocess`、`diff_order`、`window`、`hyperparameter`、`preprocessing` 或 `ensemble`。Agent 提交的标签不具权威性，系统比较解析后的完整 Pipeline；检测器替换必须保留共享数据参数、预处理和 context length。

**冻结与隔离。** 目标指标和预算在运行前冻结；目标数据集上先封闭全部计划，再执行检测器；全部分数冻结后才读取测试标签评价。每个方法沿用自己的 EasyTSAD 原生验证、停止和选模规则，选中检查点与上游最终状态使用不同身份。

**可重放的 Artifact。** 每个 Component 记录 Artifact 类型与状态，覆盖 `torch_state_dict`、`fitted_estimator`、`replay_recipe`、`tensorflow_checkpoint`。加载时校验 Method、Schema、配置、种子和 score support；文档与展示从 Evidence 派生，不构成新的事实来源。

## 实验结果

Core12 在 AIOPS 三 Schema 上的官方 point-wise F1 PA（本地评价 macro）：

| 版本 | NAIVE | ALL_IN_ONE | ZERO_SHOT |
|---|---:|---:|---:|
| V1（6 方法） | 0.913181 | 0.921905 | 0.947973 |
| Core12（12 方法） | 0.895878 | 0.900170 | 0.947973 |

V1 与公开快照比较时的本地名次分别为 4/18、3/18、1/18；这是 published-snapshot 比较，不是官方榜单提交。扩充算法池后 NAIVE 与 ALL_IN_ONE 反而下降，审计确认文件链、score 绑定、评估与展示均一致，下降主要来自两条曲线由 AR 改选 AE。后续诊断没有找到稳定优于简单参考规则的迁移信号，于是把问题收窄为**无目标反馈下一次性规划的证据利用与风险校准**。这部分负结果和诊断过程保留在完整研究仓库中。

完整的八项指标、逐曲线结果和成本记录见 [Core12 三 Schema 排行榜](docs/demo/historical-Core12-Leaderboard-3Schema.html)；V1 系统设计与六方法结果见 [V1 研究与架构报告](docs/demo/TimeSigma_V1_Research_Dossier.html)。HTML 报告可克隆后离线打开。

### 案例：AIOPS ZERO_SHOT 一次性交付

<p align="center">
<img src="docs/assets/aiops-zero-shot-leaderboard.png" width="960" alt="AIOPS ZERO_SHOT 排行榜"><br>
<sub>图 4：AIOPS ZERO_SHOT 对比排行（本地评价与冻结公开快照比较）</sub>
</p>

ZERO_SHOT 是当前交付效果最好的 Schema。Agent 只读取冻结的只读 Memory 和 15 个训练成员的 train 段 Profile，在没有任何检测器执行前封闭唯一计划：

| 项目 | 内容 |
|---|---|
| Planning Unit | 完整数据集，一个共享计划；15 个训练成员 / 14 个 held-out 成员 |
| 唯一 Pipeline | AR · z-score · diff 0 · `p = 8` |
| 分支 / Ensemble | 1 个 detector 分支 / 无 |
| Point-wise F1 PA | 0.947973 |
| 本地比较表 | 第 1 / 22 行（18 行有完整数值）；公开最佳 LSTMADalpha 为 0.9109，Δ +0.0371 |

14 条 held-out 曲线共享同一套冻结模型和分数，官方八项指标全部由这组分数计算，没有按指标拼接不同 Pipeline。

### 执行过程与 LLM 用量

ZERO_SHOT 规划阶段只发生 10 轮 Provider 调用，随后封闭计划并执行检测器：

| 指标 | 数值 |
|---|---:|
| Provider 调用 | 10 轮 |
| 累计 Token | 297,316 |
| 规划耗时 | 215.3 s（约 3.6 min） |
| 工具调用 | 14 次：`delivery_context` 1、`memory_search` 7、`memory_read` 3、`capability_lookup` 1、`delivery_preview` 1、`delivery_freeze` 1 |
| 引用 Evidence | 4 条唯一 Evidence |
| 无效计划 | 0 |
| 模型 | `deepseek-v4-pro`（profile `deepseek`，reasoning `max`） |

调用链路的构成是：先建立交付上下文，再检索并读取历史 Memory、核对能力配置，生成并预览候选 Pipeline，最后冻结唯一计划；14 条 held-out 曲线共享这一个计划，检测器只执行 1 次。以上数据均来自 Core12 三 Schema 排行榜的冻结记录。

## 快速开始

环境建议 Linux/WSL、Python 3.12.3、Node.js ≥ 22.19、Git 和 uv。以下命令均在仓库根目录执行。

```bash
uv sync --frozen --extra torch
cd pi-host && npm ci && npm run build && cd ..
```

先运行不收费、不训练、不需要 API key 的 Memory 示例：

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' .venv/bin/python -B examples/handoff/inspect_memory.py
```

预期输出 `status: PASS`，覆盖模型加载、Evidence 血缘、Memory 搜索/比较和两条 ResearchStep 读取。样例位于 `examples/handoff/sample/`，约 212 KiB，只包含 4 条 Component 和 2 条 ResearchStep，不是完整 Memory。

运行一次真实 Agent 实验需要调用付费模型，数据从固定 revision 下载：

```bash
cp pi-host/.env.example pi-host/.env   # 填写 Provider、模型 ID 和 API key
.venv/bin/python scripts/fetch_example_data.py
PYTHONPATH=. .venv/bin/python examples/prepare_research.py \
  --output runs/demo-001 --execute
```

该示例为 `TODS/234/NAIVE`，最多 1 次实验。Agent 也可能不提出新实验，检查实际生成的 `run/research-run.json` 和 ResearchStep。无 GPU 时可先跑受控的 CPU 验收入口 `--cpu-only`；它只允许 AR，不代表整个 Core12 只能在 CPU 上运行。环境、GPU/MatrixProfile 和完整运行说明见 [docs/running.md](docs/running.md)。

生成单个 canonical Component（默认 CPU、不训练）：

```bash
.venv/bin/python scripts/fetch_example_data.py
mkdir -p runs/component-demo && cp -a examples/handoff/sample/. runs/component-demo/
.venv/bin/python scripts/build_component.py \
  --memory runs/component-demo/agent-memory --data datasets/easytsad \
  --reference component/AR/naive/TODS/0 --method IsolationForest \
  --output runs/component-demo/attempt-001 --execute
```

`--execute` 依次完成训练、独立进程 replay、官方评价和候选校验；确认 `candidate/` 后再用 `--publish` 原子发布。完整参数、dry-run 和失败恢复见 [docs/running.md](docs/running.md)。

## 完整实验资产

9,561 条 Component、407 条 ResearchStep、Profiles、关联模型、原 Research 会话与 AIOPS 冻结计划通过 GitHub Release 分包分发，不进入 Git 历史：

- Release 标签：`core12-assets-20261013`
- 37 个归档分片，压缩后约 53.7 GiB，解压后约 62.8 GiB
- 必须同时下载 `asset-manifest.json`、`SHA256SUMS` 和全部分片

```bash
sha256sum -c SHA256SUMS
cat timesigma-assets.tar.gz.part-* > timesigma-assets.tar.gz
.venv/bin/python scripts/asset_bundle.py unpack \
  --archive timesigma-assets.tar.gz --output /mnt/experiment-assets
.venv/bin/python scripts/fetch_example_data.py --full
```

`unpack` 拒绝覆盖已有目录并逐文件校验哈希。资产的组成、重新生成排行榜、继续非 AIOPS Research 和新 AIOPS 三 Schema 交付的完整命令见 [docs/running.md](docs/running.md)。资产摘要见 [docs/release-assets.json](docs/release-assets.json)。

发布页自动附带的 `Source code (zip/tar.gz)` 是标签对应的仓库源码快照，与克隆源码相同，不是科学资产包。

## 仓库结构

```text
TimeSigma-GymTS/
├── pi-host/src/               # Pi Agent、Provider、Research/Delivery CLI
├── timesigma/
│   ├── algorithms/            # Core12 Catalog、检查点与 Artifact 合同
│   ├── benchmark/             # EasyTSAD 执行适配、Schema 成员与八指标评价
│   ├── profiles/              # train 段 Profile 特征与存储
│   ├── research/              # Memory、检索、候选预览、受控实验与提交
│   ├── delivery/              # 一次性规划、封闭、执行与冻结
│   ├── bridge/                # Pi ↔ Python 的 JSONL 工具协议
│   └── method.py              # EasyTSAD BaseMethod 适配
├── examples/                  # 不收费的 Memory 示例与 Research 准备入口
├── experiments/               # AIOPS 三 Schema、Research 任务与输入快照
├── scripts/                   # 取数、单 Component、Research、Delivery、资产打包
├── tests/                     # Python 行为与边界测试
├── docs/
│   ├── architecture.md        # 架构、证据模型与不变量
│   ├── running.md             # 全部操作与恢复说明
│   ├── gymts.md               # GymTS 接入映射与边界
│   ├── release-assets.json    # 已发布资产摘要
│   └── demo/                  # V1 与 Core12 历史报告（离线 HTML）
└── third_party/               # 条件导入所需的小型 adapter 定义
```

完整配置格式见 `experiments/`，公共快照与 ZERO_SHOT 成员见 `experiments/inputs/`。原始数据集和第三方运行环境不随仓库分发；EasyTSAD 固定在 revision `e7be92374a4543d7c52d6e34ef7047f4d6776be0`。

## GymTS 接入

GymTS 侧可将 `Describe` 映射到 Catalog、Schema 和工具协议，将 `Start` 封装为一次 `pi-host/dist/research-cli.js` 调用；记录层读取会话、工具事件、官方评价和 Evidence 血缘。当前仓库提供研究执行与证据接口，Python SDK、Gymnasium 环境、Simulator、SFT/RL 转换和 reward 尚未实现。接口表和接入边界见 [docs/gymts.md](docs/gymts.md)。

## 验证范围与限制

- 已验证 Python 与 Pi 测试、typecheck/build、Memory 示例、真实模型资产迁移、IsolationForest 单 Component 全链路（含 fresh-process replay）、三 Schema 与 Research 上下文 prepare、历史 HTML 重建，以及一次真实 CPU Agent 实验（TODS/234，AR `p=16→4`，完整 preview/训练/评价/ResearchStep 提交）。
- 本次交付重新验收的是 CPU 链路；共享 Schema 与 GPU 方法未在新环境重训，MatrixProfile 独立环境未重新验证。
- 重跑结果受 LLM、硬件和随机性影响，不承诺复现历史指标；历史冻结源码保存在资产包的原执行根中。
- AIOPS 已被查看，后续开发不能声称项目级严格未见测试。
- 本仓库代码采用 [MIT 许可证](LICENSE)；上游代码、数据和字体保留各自来源与许可。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 三层架构、Evidence 模型、研究闭环、Delivery 协议与设计取舍 |
| [docs/running.md](docs/running.md) | 安装、Agent、Component、完整资产、Research 与三 Schema 运行 |
| [docs/gymts.md](docs/gymts.md) | GymTS `Describe` / `Start` / 记录层映射 |
| [V1 归档报告](docs/demo/TimeSigma_V1_Research_Dossier.html) | 系统早期设计与六方法实验过程 |
| [Core12 排行榜](docs/demo/historical-Core12-Leaderboard-3Schema.html) | 当前交付版本三 Schema 官方八指标 |

## 致谢

系统构建在 Pi Agent 组件（`@earendil-works/pi-agent-core`、`@earendil-works/pi-ai`）、[EasyTSAD](https://github.com/CSTCloudOps/EasyTSAD) 及 Core12 各检测器的上游实现之上。各上游项目保留原许可。
