# TimeSigma 架构与流程

本文说明 TimeSigma 的三层分工、证据模型、研究闭环和一次性交付协议。运行命令见 [running.md](running.md)，GymTS 接入见 [gymts.md](gymts.md)。

## 1. 问题与目标

时序异常检测（TSAD）中，检测器的表现高度依赖数据集，以及预处理、差分阶数、窗口长度和超参数。目标曲线没有异常标签可用于调参；如果直接拿目标测试指标选 Pipeline，后续结果就失去了衡量泛化的意义。

TimeSigma 把"选一个完整 Pipeline"拆成两件事：

- **研究阶段**：在非目标数据集上做受控实验，积累可追溯的 Evidence，提出并检验关于迁移的假设。
- **交付阶段**：在目标数据集上只读冻结的 Memory 和 train 段信息，一次性规划全部 Planning Unit，执行、冻结分数，再交给官方 Evaluator。

研究阶段回答"经验如何形成"，交付阶段回答"经验能否在没有目标反馈时转化为一次正确决策"。两者共享 Catalog、Profile、Memory、执行与评价链，但使用不同的 Agent 流程和约束。

## 2. 三层分工

| 层 | 负责 | 不负责 |
|---|---|---|
| Pi（TypeScript） | 通用 Agent 循环、模型调用、会话、工具调用、上下文管理 | 任务语义、证据权威性、实验执行 |
| TimeSigma（Python） | Catalog、Profile、Research Memory、Pipeline 语义与候选预览、实验准入、Delivery 协议 | 检测器训练、指标计算 |
| EasyTSAD | 检测器原生生命周期、三 Schema 划分、训练/验证/选模、官方八指标 | Agent 决策、历史经验检索 |

Pi 通过 JSONL 工具桥调用 TimeSigma 的 Python 工具；TimeSigma 通过 EasyTSAD `BaseMethod` 适配器执行检测器，并消费 EasyTSAD 的原始输出生成 ComponentEvidence。三个边界各自可测试，Agent 代码不直接扫描 EasyTSAD 结果目录。

## 3. 数据与证据模型

### 3.1 ComponentEvidence

一次完整 Pipeline 在某个 canonical 任务上的执行事实，包括：

- 冻结的有效配置（算法、preprocess、diff_order、window、超参数、外层预处理、ensemble）
- 任务身份：dataset、Schema、Planning Unit、数据与 EasyTSAD revision、seed、成员
- 模型 Artifact 的引用、类型与 `selection_status`
- 异常分数及其 `score_source` 血缘
- EasyTSAD 官方八项指标与逐曲线评价

Component 的配置、Artifact、分数和评价是执行事实，写入后不可改写。

### 3.2 ResearchStepEvidence

一次受控研究转移：baseline → candidate，包含假设、实际改变的语义维度、诊断、决策和引用的旧 Evidence ID。历史解释是当时记录的理解，不是已验证的机制结论，也不作为无噪声监督标签。

新的 ResearchStep 必须只改一个语义维度（`algorithm`、`preprocess`、`diff_order`、`window`、`hyperparameter`、`preprocessing`、`ensemble`）。系统比较解析后的完整 Pipeline，不信任提交的标签。检测器替换保留共享数据参数、预处理组件、context length 和采样步长；不兼容的共享上下文直接拒绝。

### 3.3 Profile

Profile 只描述原始 train 段，不读取 test 段。当前特征覆盖尺度、差分、趋势、频谱等统计量；`naive` 用本曲线的 train 段，共享 Schema 只聚合冻结的训练成员，ZERO_SHOT 不使用 held-out 曲线。Profile 相似度是检索事实，不是迁移成功概率，也不是确定性路由器。

### 3.4 Artifact

Artifact 类型固定为 `torch_state_dict`、`fitted_estimator`、`replay_recipe`、`tensorflow_checkpoint`；`selection_status` 固定为 `available`、`unavailable`、`not_applicable`。Lifecycle 决定保存什么状态：

- 有原生验证/早停的检测器：保留原生停止规则和 tie 规则，恢复检查点后再评分。
- 上游最终状态与 TimeSigma 选中检查点分开记录；同一结果不会被混用。
- 无训练的检测器保存 replay 配置或 fitted estimator。
- 缺少验证的方法记录 `unavailable`，不伪造 best model，也不改变数据划分。

## 4. 研究闭环

```text
读取 Memory / Profile
        │
        ▼
提出假设 ──► preview 解析后的候选 Pipeline
        │             │
        │       只有一个实际语义维度？
        │             │
        ▼             ▼
冻结受控 scope ──► 执行 EasyTSAD 原生训练/选模/评分
                        │
                        ▼
                  官方八指标评价
                        │
                        ▼
            诊断、下一动作、提交 ResearchStep
                        │
                        └──► 新的 ComponentEvidence / ResearchStepEvidence
```

约束：

- 目标指标由用户在运行前声明；一个变体、一个 Schema 的一套冻结分数生成全部八项指标，不拼接不同变体的指标列。
- 实验次数、墙钟、Provider 请求与 token 预算在运行前冻结，LLM 不能增加。
- Memory 是只读或隔离工作副本；AIOPS 结果、标签、checkpoint 和诊断不写入持久 Memory。
- 失败、负结果和低分保留原样；重试只用于工程故障，不因指标差而重跑。
- 评估测试标签只由 EasyTSAD Evaluator 读取，不进入 Agent、Profile、Memory 或选模。

## 5. 一次性交付（AIOPS 三 Schema）

交付协议与 Research 的关键区别是**先封闭、后执行、最后评价**：

1. 读取冻结的只读 Memory 与 train-only Profile，没有目标结果 baseline。
2. Agent 为全部 Planning Unit 规划 Pipeline，形成唯一合法候选。
3. 全部计划封闭并审计后，才开始任何检测器执行。
4. 执行冻结的 Planned Pipeline 与声明的本地补充默认方法。
5. 全部所需异常分数冻结后，EasyTSAD 官方 Evaluator 读取测试标签，计算八项指标。
6. 与冻结的公开快照比较并生成 HTML。公开值保留原样，缺失值保持缺失，不补零。

三个 Schema 的规划粒度遵循 EasyTSAD：

| Schema | Planning Unit | 说明 |
|---|---|---|
| `naive` | 单条曲线 | 每条曲线独立规划、独立执行 |
| `all_in_one` | 完整数据集 | 一个计划，共享训练/选模，测试全部成员 |
| `zero_shot` | 完整数据集 | 只训练冻结训练成员，评价 held-out 成员；原生 min-max/z-score 仍按各曲线无标签 train 分区拟合 |

AIOPS 结果不回流 Memory，不因成绩重开规划。排行榜是本地评价与已发表公开快照的比较，不声称官方提交或 SOTA。

## 6. 执行与复现绑定

一次运行冻结并校验：

- 有效配置 `configuration.toml`，包括 `preprocess` 与 `diff_order`
- 数据 revision、EasyTSAD revision、seed、Schema 成员
- 冻结源码快照与 Planner 输入
- Artifact 路径、哈希与加载兼容性
- 分数摘要、长度与有限性

历史运行根和回执不可改写。换机器应从输入资产创建新 run，不批量替换冻结路径。展示页与排行榜从 Evidence 重建，不是新的科学事实来源。

## 7. 设计取舍

**为什么用确定性代码管理合约？** Schema 兼容性、预算、单维度变更、分数与评价的先后顺序必须可机器验证；把这些交给 LLM 会让实验结果无法审计。

**为什么 Memory 是 LLM-first？** 检索、读取、采纳与拒绝由 LLM 决定，工具只返回事实并执行可见性约束，不返回推荐赢家。这样研究阶段才能观察 Agent 如何在证据之间做选择，而不是复现一个确定性路由器。

**为什么保留负结果？** 扩充算法池后 AIOPS 没有提升，且新增 Evidence 的诊断多数没有稳定收益。这些结果说明"有记忆"不等于"会决策"；保留它们才能定位问题是一次性规划的证据呈现、适用边界还是风险校准。

## 8. 已知边界

- 当前 12 个方法都是 EasyTSAD 原生方法；Ensemble 受白名单、两分支、平均秩/等权融合等限制。
- Profile 相似度不是收益可迁移的证明；跨数据集迁移仍是开放问题。
- 研究资产是稀疏、自适应收集的转移记录，不是完整干预性能矩阵。
- 交付验证覆盖 CPU 链路和部分 GPU 方法的历史结果；新环境未重训全部共享 Schema 与 GPU 检测器。
