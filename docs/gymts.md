# GymTS 接入说明

本仓库是 TimeSigma 面向 GymTS 的交接版本，保留 Core12 的完整执行链、研究循环、三 Schema 交付和 Evidence 记录，同时排除了原研究仓库中的批量 Component 调度器与后续优化诊断工具。

## 1. 映射关系

| GymTS 接口 | 本仓库对应 | 说明 |
|---|---|---|
| `Describe` | `timesigma/algorithms/catalog.py`、Schema 能力与 `timesigma/bridge/` | 返回检测器、Schema 资格、参数约束、Artifact 类型与工具协议定义 |
| `Start` | `pi-host/dist/research-cli.js`（由 `script/run_research.py` 或 `examples/prepare_research.py` 准备） | 一次受控 Research 会话，带冻结 scope、指标和预算 |
| 记录层 | `pi-host/src/research-cli.ts`、`sessions/`、`provider.jsonl`、EasyTSAD 官方评价、Evidence 血缘 | 读取会话、工具事件、官方八指标评价和 ResearchStep/ComponentEvidence 引用 |

`examples/prepare_research.py` 展示最小准备流程：校验数据 provenance、构造 scope、复制隔离 Memory、调用 `research.context` 验证边界，再生成启动命令。`--execute` 才会调用 Provider 和执行检测器。

## 2. 当前 Core12 范围

| 能力 | 内容 |
|---|---|
| 检测器 | AR、AE、AnomalyTransformer、MatrixProfile、LOF、OCSVM、LSTMADalpha、LSTMADbeta、FITS、FCVAE、IsolationForest、DCdetector |
| Schema | `naive`：12 个方法；`all_in_one` / `zero_shot`：10 个方法，LOF/OCSVM 为 N/A |
| 训练/选模 | 各方法保留 EasyTSAD 原生训练、验证、停止与选模规则 |
| 指标 | EasyTSAD 官方八项指标，目标指标在 scope 中冻结 |
| Ensemble | 限于已有白名单、两分支和原生分数对齐规则 |

## 3. 尚未实现

以下能力**不在**本仓库中，GymTS 侧如需使用应基于现有接口自行实现：

- Python SDK 与 Gymnasium 环境
- Simulator 与多步 rollout 调度
- SFT/RL 数据转换与 reward 计算
- 历史批量 Component 队列（本仓库只提供单任务 `scripts/build_component.py`）
- 后续优化诊断工具（`tools/decision_diagnostic/` 等保留在原研究仓库）

## 4. 交接边界

- 代码使用本仓库 `main` 分支；科学资产在 Release `core12-assets-20261013`，不进 Git。
- `examples/handoff/sample/` 是小型真实样例，只用于验证接口与加载，不是完整 Memory。
- 完整实验需先导入 Release 资产并准备固定 revision 的数据，见 [running.md](running.md)。
- 接入新方法必须完成 Catalog、原生 lifecycle、Artifact/replay、官方八指标和 qualification 审阅，不能只注册名称。
