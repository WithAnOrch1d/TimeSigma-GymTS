<div align="center">

# TimeSigma

**An Auditable Research Agent for Time-Series Anomaly Detection**

[![Python](https://img.shields.io/badge/Python-3.12-3776ab)](https://www.python.org/)
[![Node](https://img.shields.io/badge/Node.js-%E2%89%A522.19-339933)](https://nodejs.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c)](https://pytorch.org/)
[![EasyTSAD](https://img.shields.io/badge/EasyTSAD-e7be923-2ea44f)](https://github.com/CSTCloudOps/EasyTSAD)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

<p><a href="README.md">简体中文</a> | <b>English</b></p>

</div>

This repository is the GymTS handoff version of TimeSigma. It provides the full execution chain for the Core12 detectors, historical scientific and research evidence assets, and reproducible entry points for research, three-schema delivery, and leaderboards.

## Introduction

Time-series anomaly detection (TSAD) has no universally best detector. On the same series, differences in algorithm, preprocessing, differencing order, window length, and hyperparameters often matter more than the algorithm itself. Manual tuning depends on target labels, while automatic selection can easily transfer lessons learned on historical datasets to a new curve in the wrong way.

TimeSigma frames full-Pipeline selection as an **auditable research agent**:

1. On non-target datasets, the agent reads historical Evidence and curve Profiles, proposes a single-dimension hypothesis, and runs an experiment. EasyTSAD reports the official metrics, and the experiment is recorded as a new ResearchStep.
2. On the target dataset, the agent reads only frozen, read-only Memory and train-side information, then plans the Pipelines for all Planning Units in one shot. Detectors may run only after every plan has been closed.
3. All scores are frozen before they are passed to the official EasyTSAD Evaluator. Target results never flow back into Memory and never trigger replanning.

Test labels are never exposed to the LLM; every historical conclusion, configuration, and metric traces back to a specific Evidence record, Artifact, and pinned source. TimeSigma is not trying to propose another detector. It studies **how limited historical experience can be turned into reliable one-shot Pipeline decisions**.

| Aspect | Content |
|---|---|
| Detectors | 12 native EasyTSAD methods (Core12) |
| Training schemas | `naive`, `all_in_one`, `zero_shot`; NAIVE supports 12 methods, shared schemas support 10 |
| Target dataset | AIOPS (29 curves; ZERO_SHOT uses 15 training / 14 held-out curves) |
| Historical datasets | NAB, NEK, TODS, UCR, WSD, Yahoo |
| Research assets | 9,561 ComponentEvidence records, 407 ResearchStepEvidence records |
| Metrics | EasyTSAD's eight official metrics; default target is point-wise F1 PA |

## System Architecture

<p align="center">
<img src="docs/assets/architecture.svg" width="820" alt="TimeSigma three-layer system architecture"><br>
<sub>Figure 1: The three layers — Pi, TimeSigma, and EasyTSAD</sub>
</p>

Pi provides generic agent capabilities; TimeSigma owns task semantics, evidence, and policy constraints; EasyTSAD is the single training and evaluation substrate. TimeSigma never reads test labels directly, and all displays and leaderboards are derived from Evidence. For the detailed model, fields, and invariants, see [docs/architecture.md](docs/architecture.md).

### Research Workflow

Both paths share the same three-layer structure. The upper diagram shows the controlled non-AIOPS development loop; the lower diagram shows one-shot AIOPS planning and unified evaluation.

<p align="center">
<img src="docs/assets/workflow-development.svg" width="900" alt="TimeSigma Workflow: non-AIOPS development research"><br>
<sub>Figure 2: Non-AIOPS development research loop</sub>
</p>

<p align="center">
<img src="docs/assets/workflow-aiops.svg" width="900" alt="TimeSigma Workflow: formal AIOPS delivery"><br>
<sub>Figure 3: AIOPS one-shot planning and unified evaluation</sub>
</p>

## Core Design

**Two evidence types with separate roles.** ComponentEvidence is the actual execution result of a complete Pipeline (frozen configuration, Artifact, scores, and official metrics). ResearchStepEvidence is a controlled research transition (baseline → candidate, hypothesis, diagnosis, and decision). Historical interpretations are kept as they were recorded and treated as hypotheses from that time, not as causal conclusions.

**Controlled single-dimension changes.** A new ResearchStep changes exactly one actual semantic dimension: `algorithm`, `preprocess`, `diff_order`, `window`, `hyperparameter`, `preprocessing`, or `ensemble`. The label submitted by the agent is not authoritative; the system compares the resolved complete Pipelines. Replacing a detector must preserve shared data parameters, preprocessing, and context length.

**Freezing and isolation.** The target metric and budget are frozen before a run. On the target dataset, all plans are closed before any detector runs, and test labels are read only after all scores are frozen. Each method follows its own native EasyTSAD validation, stopping, and model-selection rules; selected checkpoints and upstream final states carry distinct identities.

**Replayable artifacts.** Each Component records its Artifact type and status, covering `torch_state_dict`, `fitted_estimator`, `replay_recipe`, and `tensorflow_checkpoint`. Loading verifies Method, schema, configuration, seed, and score support. Documentation and displays are derived from Evidence and do not constitute new sources of fact.

## Results

Official point-wise F1 PA for Core12 on AIOPS across the three schemas (local macro evaluation):

| Version | NAIVE | ALL_IN_ONE | ZERO_SHOT |
|---|---:|---:|---:|
| V1 (6 methods) | 0.913181 | 0.921905 | 0.947973 |
| Core12 (12 methods) | 0.895878 | 0.900170 | 0.947973 |

When compared with the published snapshot, the local ranks of V1 are 4/18, 3/18, and 1/18 respectively; these are published-snapshot comparisons, not official leaderboard submissions. Expanding the algorithm pool unexpectedly lowered NAIVE and ALL_IN_ONE. The audit confirmed that the file chain, score binding, evaluation, and presentation were consistent; the drop came mainly from two curves switching from AR to AE. Follow-up diagnosis found no transfer signal reliably better than a simple reference rule, so the problem was narrowed to **evidence use and risk calibration in one-shot planning without target feedback**. These negative results and the diagnostic process are preserved in the full research repository.

See the [Core12 three-schema leaderboard](docs/demo/historical-Core12-Leaderboard-3Schema.html) for all eight metrics, per-curve results, and cost records, and the [V1 research and architecture dossier](docs/demo/TimeSigma_V1_Research_Dossier.html) for the V1 system design and six-method results. The HTML reports can be opened offline after cloning.

### Case Study: AIOPS ZERO_SHOT One-Shot Delivery

<p align="center">
<img src="docs/assets/aiops-zero-shot-leaderboard.png" width="960" alt="AIOPS ZERO_SHOT leaderboard"><br>
<sub>Figure 4: AIOPS ZERO_SHOT comparison leaderboard (local evaluation against a frozen published snapshot)</sub>
</p>

ZERO_SHOT is the best-performing schema in the current delivery. The agent reads only frozen, read-only Memory and train-side Profiles of the 15 training members, then closes the sole plan before any detector executes:

| Item | Details |
|---|---|
| Planning Unit | Complete dataset, one shared plan; 15 training members / 14 held-out members |
| Sole Pipeline | AR · z-score · diff 0 · `p = 8` |
| Branches / Ensemble | 1 detector branch / none |
| Point-wise F1 PA | 0.947973 |
| Local comparison table | Rank 1 / 22 rows (18 rows with complete values); best published LSTMADalpha is 0.9109, Δ +0.0371 |

The 14 held-out curves share the same set of frozen models and scores, and all eight official metrics are computed from this set of scores; there is no splicing of different Pipelines by metric.

### Execution Process and LLM Usage

ZERO_SHOT planning takes only 10 provider calls before the plan is closed and the detector runs:

| Metric | Value |
|---|---:|
| Provider calls | 10 turns |
| Total tokens | 297,316 |
| Planning wall time | 215.3 s (about 3.6 min) |
| Tool calls | 14 calls: `delivery_context` 1, `memory_search` 7, `memory_read` 3, `capability_lookup` 1, `delivery_preview` 1, `delivery_freeze` 1 |
| Cited evidence | 4 unique Evidence records |
| Invalid plans | 0 |
| Model | `deepseek-v4-pro` (profile `deepseek`, reasoning `max`) |

The call path builds the delivery context, searches and reads historical Memory, checks capability configuration, previews a candidate Pipeline, and finally freezes the sole plan. All 14 held-out curves share that one plan, and the detector executes once. All figures come from the frozen Core12 three-schema leaderboard data.

## Quick Start

Linux/WSL, Python 3.12.3, Node.js ≥ 22.19, Git, and uv are recommended. Run the following commands from the repository root.

```bash
uv sync --frozen --extra torch
cd pi-host && npm ci && npm run build && cd ..
```

First run the free Memory example, which requires no training and no API key:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' .venv/bin/python -B examples/handoff/inspect_memory.py
```

The expected output is `status: PASS`, covering model loading, Evidence lineage, Memory search/comparison, and reading two ResearchSteps. The sample lives in `examples/handoff/sample/`, is about 212 KiB, and contains only 4 Components and 2 ResearchSteps, not the full Memory.

Running a real agent experiment requires a paid model and downloads data at a pinned revision:

```bash
cp pi-host/.env.example pi-host/.env   # fill in Provider, model ID, and API key
.venv/bin/python scripts/fetch_example_data.py
PYTHONPATH=. .venv/bin/python examples/prepare_research.py \
  --output runs/demo-001 --execute
```

This example uses `TODS/234/NAIVE` with at most 1 experiment. The agent may also propose no new experiment, so inspect the generated `run/research-run.json` and ResearchSteps. Without a GPU, first try the controlled CPU acceptance entry `--cpu-only`; it allows only AR and does not imply that the whole Core12 runs only on CPU. See [docs/running.md](docs/running.md) for environment setup, GPU/MatrixProfile details, and full run instructions.

Build a single canonical Component (CPU, no training by default):

```bash
.venv/bin/python scripts/fetch_example_data.py
mkdir -p runs/component-demo && cp -a examples/handoff/sample/. runs/component-demo/
.venv/bin/python scripts/build_component.py \
  --memory runs/component-demo/agent-memory --data datasets/easytsad \
  --reference component/AR/naive/TODS/0 --method IsolationForest \
  --output runs/component-demo/attempt-001 --execute
```

`--execute` runs training, fresh-process replay, official evaluation, and candidate validation in order. After inspecting `candidate/`, publish atomically with `--publish`. See [docs/running.md](docs/running.md) for full arguments, dry runs, and failure recovery.

## Full Experimental Assets

9,561 Components, 407 ResearchSteps, Profiles, associated models, original Research sessions, and frozen AIOPS plans are distributed as GitHub Release shards rather than committed to Git history:

- Release tag: `core12-assets-20261013`
- 37 archive shards, about 53.7 GiB compressed and 62.8 GiB extracted
- `asset-manifest.json`, `SHA256SUMS`, and all shards must be downloaded

```bash
sha256sum -c SHA256SUMS
cat timesigma-assets.tar.gz.part-* > timesigma-assets.tar.gz
.venv/bin/python scripts/asset_bundle.py unpack \
  --archive timesigma-assets.tar.gz --output /mnt/experiment-assets
.venv/bin/python scripts/fetch_example_data.py --full
```

`unpack` refuses to overwrite an existing directory and verifies hashes file by file. See [docs/running.md](docs/running.md) for asset contents, leaderboard regeneration, continuing non-AIOPS Research, and full commands for new AIOPS three-schema delivery. The asset summary is in [docs/release-assets.json](docs/release-assets.json).

The `Source code (zip/tar.gz)` links that the release page adds automatically are repository source snapshots for the tag. They match the cloned source and are not the scientific asset bundle.

## Repository Structure

```text
TimeSigma-GymTS/
├── pi-host/src/               # Pi Agent, providers, Research/Delivery CLIs
├── timesigma/
│   ├── algorithms/            # Core12 catalog, checkpoint and Artifact contracts
│   ├── benchmark/             # EasyTSAD execution adapter, schema membership and eight-metric evaluation
│   ├── profiles/              # train-side Profile features and storage
│   ├── research/              # Memory, retrieval, candidate preview, controlled experiments and submission
│   ├── delivery/              # one-shot planning, closure, execution and freezing
│   ├── bridge/                # Pi ↔ Python JSONL tool protocol
│   └── method.py              # EasyTSAD BaseMethod adapter
├── examples/                  # free Memory example and Research preparation entry points
├── experiments/               # AIOPS three schemas, Research tasks and input snapshots
├── scripts/                   # data fetch, single Component, Research, Delivery and asset packing
├── tests/                     # Python behavior and boundary tests
├── docs/
│   ├── architecture.md        # architecture, evidence model and invariants
│   ├── running.md             # all operations and recovery instructions
│   ├── gymts.md               # GymTS integration mapping and boundaries
│   ├── release-assets.json    # published asset summary
│   └── demo/                  # historical V1 and Core12 reports (offline HTML)
└── third_party/               # small adapter definitions for conditional imports
```

Full configuration formats are under `experiments/`; the public snapshot and ZERO_SHOT membership are under `experiments/inputs/`. Raw datasets and third-party runtimes are not distributed with the repository; EasyTSAD is pinned at revision `e7be92374a4543d7c52d6e34ef7047f4d6776be0`.

## GymTS Integration

On the GymTS side, `Describe` can map to the catalog, schemas, and tool protocol, while `Start` can wrap one invocation of `pi-host/dist/research-cli.js`. The record layer reads sessions, tool events, official evaluations, and Evidence lineage. This repository currently provides research execution and evidence interfaces; the Python SDK, Gymnasium environment, Simulator, SFT/RL conversion, and reward are not yet implemented. See [docs/gymts.md](docs/gymts.md) for the interface table and integration boundaries.

## Validation Scope and Limitations

- Verified: Python and Pi tests, typecheck/build, the Memory example, migration of real model assets, the full IsolationForest single-Component chain (including fresh-process replay), three-schema and Research context preparation, historical HTML rebuilds, and one real CPU agent experiment (TODS/234, AR `p=16→4`, full preview/training/evaluation/ResearchStep submission).
- This delivery re-validated the CPU path; shared schemas and GPU methods were not retrained in the new environment, and the independent MatrixProfile environment was not re-verified.
- Reruns depend on the LLM, hardware, and randomness; historical metrics are not guaranteed to reproduce. Historical frozen source is kept in the original execution roots inside the asset bundle.
- AIOPS has already been examined; later development cannot claim a strictly unseen project-level test set.
- This repository's code is under the [MIT License](LICENSE); upstream code, data, and fonts retain their own sources and licenses.

## Documentation

| Document | Content |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Three-layer architecture, Evidence model, research loop, Delivery protocol, and design trade-offs |
| [docs/running.md](docs/running.md) | Installation, Agent, Component, full assets, Research, and three-schema operation |
| [docs/gymts.md](docs/gymts.md) | GymTS `Describe` / `Start` / record-layer mapping |
| [V1 archived report](docs/demo/TimeSigma_V1_Research_Dossier.html) | Early system design and six-method experiment process |
| [Core12 leaderboard](docs/demo/historical-Core12-Leaderboard-3Schema.html) | Official eight metrics for the current delivery across three schemas |

## Acknowledgements

The system is built on Pi Agent components (`@earendil-works/pi-agent-core`, `@earendil-works/pi-ai`), [EasyTSAD](https://github.com/CSTCloudOps/EasyTSAD), and the upstream implementations of the Core12 detectors. Each upstream project retains its original license.
