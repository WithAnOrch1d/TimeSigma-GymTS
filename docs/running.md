# 运行说明

所有命令从仓库根目录执行。概览见 [README](../README.md)，架构见 [architecture.md](architecture.md)。

## 1. 安装环境

建议 Linux/WSL、Python 3.12.3、Node.js ≥ 22.19.0、Git 和 uv。环境由使用者安装，不随仓库分发。

```bash
uv sync --frozen --extra torch
cd pi-host
npm ci
npm run build
cd ..
```

Python 依赖由 `uv.lock` 锁定，EasyTSAD 固定在 revision `e7be92374a4543d7c52d6e34ef7047f4d6776be0`；Pi 依赖由 `package-lock.json` 锁定。PyTorch 使用 2.5.1 CUDA 12.1 wheel，可在 CPU 上加载小型样例；神经方法可能需要 GPU 及对应的 NVIDIA 驱动。

MatrixProfile 需要独立的 Python 3.9 环境：

```bash
uv venv --python 3.9 .runtimes/easytsad-python39
uv pip install --python .runtimes/easytsad-python39/bin/python -e '.[matrix-profile]'
```

## 2. Memory 示例（不收费、不训练）

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' .venv/bin/python -B examples/handoff/inspect_memory.py
```

预期输出 `status: PASS`，覆盖模型加载、Evidence 血缘、Memory 搜索、比较和两条 ResearchStep 读取。无需原始数据、GPU 或 API key，不写 Memory。

`examples/handoff/sample/` 附带约 212 KiB 真实数据：AR/OCSVM 在 TODS/0、234 的 4 个 Component，AR/234 的 2 个 ResearchStep，相关模型和 15 条 TODS Profile。比较表中未附带的 LOF 记录保持 `missing`，不视为零分。样例的 manifest 保留原六数据集声明，但只有这 6 条 Evidence；它不是完整 Memory，也不应回写原始科学资产。来源和文件校验见 `examples/handoff/sample-source.json`。Artifact 加载检查不等于数值 replay，指标和解释均为原历史记录。

## 3. 跑一次真实 Agent 实验

本入口没有 CPU 算法限制，Agent 可在 Core12 中选择符合当前 Schema 的方法。需要准备所选方法的 GPU 或 MatrixProfile 运行环境。

```bash
cp pi-host/.env.example pi-host/.env   # 填写 Provider、模型 ID 和 API key，不要提交真实 .env
.venv/bin/python scripts/fetch_example_data.py
PYTHONPATH=. .venv/bin/python examples/prepare_research.py \
  --output runs/demo-001 --execute
```

数据脚本从固定上游 revision 下载 TODS；实验执行时不临时获取数据。示例为 `TODS/234/NAIVE`，最多 1 次实验、1200 秒、24 次 Provider 请求、200,000 tokens。`--execute` 会调用付费模型并可能训练；省略时只准备 scope、上下文和启动命令。若已准备目录，执行打印的启动命令，不要再次 prepare 到同一路径。

Agent 也可能不提出新实验，或者实验没有提升；请检查实际生成的 `run/research-run.json` 和新的 ResearchStep，而不是只看进程退出码。运行目录结构：

```text
runs/demo-001/
├── scope.json / context.json / launch.json
├── memory/agent-memory/      # 本次独立可写副本
├── memory/profiles/
└── run/
    ├── research-run.json     # 状态、预算与用量
    ├── provider.jsonl        # Provider 事件
    ├── sessions/             # Pi 对话与工具事件
    └── experiments/          # 配置、反馈、Artifact 与官方评价
```

原样例不变。保留失败目录，不通过删除记录重置预算。完整对话保存在 `sessions` 和 Provider 事件中。

### CPU / GPU 选择

| 场景 | 使用方式 |
|---|---|
| 正常 Core12 Agent 实验 | 使用通用入口，不加 `--cpu-only`；检测器沿用各自原生设备行为与 Runtime 要求 |
| 使用指定 GPU | 配好驱动与 CUDA 兼容 PyTorch，在命令前设置 `CUDA_VISIBLE_DEVICES=0`；这只指定可见设备，不强制 CPU 方法转为 GPU 方法 |
| 无 GPU，先验证真实 Agent 链路 | 使用 `--cpu-only`，仅允许 AR 受控实验 |
| 生成单任务 Component | 使用 `scripts/build_component.py`；默认 CPU，GPU 执行显式传 `--device cuda` |

例如在有 GPU 的机器上运行同一个 Agent 入口：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python examples/prepare_research.py \
  --output runs/gpu-agent-001 --execute
```

### 无 GPU 时的 CPU 验收示例

```bash
PYTHONPATH=. .venv/bin/python examples/prepare_research.py \
  --output runs/cpu-agent-001 --cpu-only --execute
```

仍使用真实 Pi/Provider、Memory、preview、训练、评价和 ResearchStep 提交。`--cpu-only` 是 `examples/prepare_research.py` 的验收包装器，通过 `examples/cpu_research.mjs` 包装现有 Agent，只允许经过 preview 的 AR 且无 ensemble/额外 operators 的 Pipeline 进入执行；它不修改生产 Core12 Catalog。为了验证链路，Agent 可能会提出一个受控 AR 参数或 context-length 假设，最多 1 次实验，预算同上，会调用付费模型。

## 4. 生成单任务 Component

接入新方法需要开发适配，不能只往 Catalog 里加名称。可参考仓库已有的 `timesigma/algorithms/isolation_forest/`：

1. 固定上游源码/许可和依赖；在 `pyproject.toml` 声明依赖并同步 `uv.lock`，需要特殊 Python 环境时声明独立 runtime。不要提交本机环境。
2. 实现或复用 EasyTSAD `BaseMethod` 接口及原生 `config.toml`，保留训练、验证、停止和评分语义。禁止把不同曲线拼起来伪造共享 Schema。
3. 在 `timesigma/algorithms/catalog.py` 声明 `AlgorithmSpec`：模块、参数约束、Schema 资格、原生 selection、Artifact 类型和 score support。资格未完成时保持 `agent_available=False`；这不阻止本入口生成审阅候选，但禁止发布。
4. 按生命周期补齐 `algorithms/checkpoint.py` 或 `artifacts.py`、`benchmark/artifacts.py`、`benchmark/input_contract.py` 中实际需要的绑定。现有 Artifact 类型不足时先解决合同，不能伪装成其他类型。Agent 参数空间还涉及 `research/pipeline_space.py`、`pipeline.py` 和 `semantics.py`，须检查方法参数及 context-length 映射。
5. 分别验证真实支持的 Schema、原生选模、独立进程加载/replay 和官方八指标，再审阅开放 Agent 资格。一个任务通过不代表全部 Schema 和数据集已完成 qualification。

`scripts/build_component.py` 提供**一个 canonical 任务**的顺序执行入口。NAIVE 是一条曲线；ALL_IN_ONE/ZERO_SHOT 是一整个原有 dataset planning unit。它从指定的已有 Component 继承任务，使用新方法的完整官方默认配置及原 Memory 的 seed/revision/split；不自动改默认参数或生成新 split。共享 Schema 必须传入该 Schema 的真实参考 Evidence，样例只有 NAIVE。

先创建独立工作 Memory 并下载 TODS；下面的 IsolationForest 例子生成样例中缺失的 Component，不修改附带样例或历史归档：

```bash
.venv/bin/python scripts/fetch_example_data.py
mkdir -p runs/component-demo
cp -a examples/handoff/sample/. runs/component-demo/
.venv/bin/python scripts/build_component.py \
  --memory runs/component-demo/agent-memory --data datasets/easytsad \
  --reference component/AR/naive/TODS/0 --method IsolationForest \
  --output runs/component-demo/attempt-001
# 核对 dry-run 后，用相同参数加 --execute 开始一次原生训练。
.venv/bin/python scripts/build_component.py \
  --memory runs/component-demo/agent-memory --data datasets/easytsad \
  --reference component/AR/naive/TODS/0 --method IsolationForest \
  --output runs/component-demo/attempt-001 --execute
# ADMISSION_READY 后审阅 candidate，再显式发布到上述工作 Memory。
.venv/bin/python scripts/build_component.py \
  --output runs/component-demo/attempt-001 --publish
```

默认每阶段 600 秒、4 GiB RAM、1 CPU、CPU 设备；可在运行前用 `--seconds-per-stage`、`--memory-mb`、`--cpu-cores`、`--device cuda` 明确设置。保留 10 GiB 磁盘余量。默认不训练；`--execute` 执行 train → fresh-process replay → 官方评价 → parser/Artifact 校验，生成 `candidate/`。`--publish` 检查候选完整性后原子发布，沿用原 Evidence 格式。已有同任务同默认配置且 Artifact 有效时返回 `SKIP_EXISTING`，不重训/覆盖；不同配置占用同一 ID 时拒绝覆盖。

`plan.json`、阶段日志/资源结果、`replay.json` 和 `status.json` 留在 attempt 目录，科学分数/评价和必要血缘随 candidate 保存。失败保留原 attempt；修复工程原因后使用新目录，参数和 split 不应因低分改变。本入口没有批量队列或自动重试，也不代替新算法 qualification 审阅。不要与其他 Memory 写入器同时发布。

## 5. 完整实验资产与数据

完整科学资产通过仓库的 [Releases 页面](https://github.com/WithAnOrch1d/TimeSigma-GymTS/releases) 分包分发，不放入 Git 历史。选择 `core12-assets-20261013` 版本，在 **Assets** 中下载全部分片、`asset-manifest.json` 和 `SHA256SUMS`。代码使用仓库 `main` 分支；Release 自动附带的 `Source code (zip/tar.gz)` 是标签时的源码，不是历史科学资产包。

资产摘要见 [release-assets.json](release-assets.json)：压缩后约 53.7 GiB，解压逻辑大小约 62.8 GiB，包含 9,561 Component、407 ResearchStep、Profiles、关联模型，以及原 Research 会话和 AIOPS 计划、分数、评价、冻结源码。原始数据集另外从固定版本获取，须遵循上游使用条款。

下载全部分片、`SHA256SUMS` 和清单后，在空间充足的实验机器上执行：

```bash
sha256sum -c SHA256SUMS
cat timesigma-assets.tar.gz.part-* > timesigma-assets.tar.gz
.venv/bin/python scripts/asset_bundle.py unpack \
  --archive timesigma-assets.tar.gz --output /mnt/experiment-assets
.venv/bin/python scripts/fetch_example_data.py --full
```

`/mnt/experiment-assets` 是示例路径，可替换为自己的磁盘目录。解压目标必须不存在，程序拒绝覆盖并逐文件验证哈希。需预留压缩包、解压资产和后续实验空间；不改写原 Evidence、checkpoint 或历史回执。

### 查看或重新生成原排行榜

不下载完整资产也可先用浏览器打开附带的 [Core12 历史排行榜](demo/historical-Core12-Leaderboard-3Schema.html)。下载资产后可以重新核对原官方结果并生成 HTML，无需 LLM 或训练：

```bash
.venv/bin/python scripts/render_history.py \
  --assets /mnt/experiment-assets \
  --output runs/history-view/TimeSigma_AIOPS_Leaderboard_3Schema.html
```

程序核对本地八指标、公共快照和排名，沿用保存的规划统计，不访问旧服务器路径。重新生成的 HTML 不要求与原 HTML 逐字节一致。

### 继续非 AIOPS Research（可选）

可以直接使用已有 Component，不必重训 9,561 项。继续研究应保留只读归档，另建工作 Memory；支持 reflink 的文件系统可减少起始复制空间，否则需要额外磁盘空间。

```bash
mkdir -p /mnt/research-work
cp -a --reflink=auto /mnt/experiment-assets/runs/agent-memory /mnt/research-work/
cp -a --reflink=auto /mnt/experiment-assets/runs/profiles /mnt/research-work/
PYTHONPATH=. .venv/bin/python scripts/run_research.py prepare \
  --data datasets/easytsad --memory /mnt/research-work/agent-memory \
  --output runs/research-001 --tasks experiments/research-tasks.json
PYTHONPATH=. .venv/bin/python scripts/run_research.py run \
  --output runs/research-001 --execute
```

`research-tasks.json` 保留原 36 个非 AIOPS 任务及成员顺序，每项最多 12 次实验。48 次 Provider 请求/480,000 tokens 等是原初始预算模板，不是历史恢复后的累计预算，也不保证足够执行 12 次实验。使用者在 prepare 前确认预算，或另存缩小的任务清单。新研究从 407 条最终 Memory 继续，不是原 199 条起点的精确复跑。

任务顺序执行，成功项跳过；失败/中断保留状态和用量，按现有 CLI 合同进行预算保持的恢复，不自动无限重试。不会为凑数量生成 Evidence，也不会自动启动 AIOPS。

### 新 AIOPS 三 Schema 排行榜

使用原最终 Memory，或新 Research 完成后的工作 Memory；运行期间不要同时修改它。`experiments/aiops-*.json` 保留原成员、seed、预算、补充算法和公共快照。确认本机 `.env` 与配置的 Provider 字段一致：其中模型是历史值，更换模型或预算应在 prepare 前明确设置，并视为新的实验条件。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_delivery.py prepare \
  --data datasets/easytsad \
  --memory /mnt/experiment-assets/runs/agent-memory \
  --output runs/aiops-001
PYTHONPATH=. .venv/bin/python scripts/run_delivery.py run \
  --output runs/aiops-001 --execute
```

一次启动按顺序完成：三 Schema 全部规划并封闭 → TimeSigma 评分 → 冻结的补充算法评分 → 全部分数冻结 → 官方八指标评价 → HTML。NAIVE 为 29 曲线，ALL_IN_ONE 为完整 29 曲线，ZERO_SHOT 保留原 15 训练 / 14 held-out 成员。标签只供官方评价，AIOPS 结果不写入研究 Memory，不因结果不好重新规划。

补充默认算法为 NAIVE 的 IsolationForest/DCdetector/OCSVM/LOF，以及共享 Schema 的 IsolationForest/DCdetector；LOF/OCSVM 共享保持 N/A。公共快照已有算法的成绩保留原值，不是所有公共算法都在本机重训。

输出在 `runs/aiops-001/TimeSigma_AIOPS_Leaderboard_3Schema.html` 和 `summary/three-schema-summary.json`。重复启动保留已完成阶段。修复工程故障后可显式加 `--retry-failed`，仍受冻结的执行/评价次数限制；规划失败不自动获得新 Provider 预算。

## 6. 路径、结果与验证范围

- 配置使用相对资源路径；prepare 根据 `--data`、`--memory`、`--output` 生成本机路径和绑定。冻结后不移动运行目录或替换源码/输入；换机器应从输入资产创建新 run，不能批量替换历史回执中的路径。

测试命令：

```bash
.venv/bin/python -m pytest tests -q
cd pi-host
npm run typecheck
npm test -- --no-file-parallelism
npm run build
cd ..
# 可选：生成上传清单并在新目录中验证交付文件。
.venv/bin/python scripts/check_release.py --output runs/release-check --test
```

环境、原始数据、大型科学资产和密钥不进入 Git。使用者安装环境、提供自己的模型账户；本仓库代码采用 MIT 许可证，见 [LICENSE](../LICENSE)；上游代码、数据和字体保留各自来源及许可。
