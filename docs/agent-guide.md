# Agent 操作指南

[English](agent-guide.en.md) · [仓库指令](../AGENTS.md) · [运行器参考](../runners/README.md)

从基准仓库根目录执行以下命令。`benchmarks/` 定义工作负载和测量方法，`runners/` 执行 CUDA 批次，`dashboard/` 维护并提供看板数据，`data/` 保存随仓库分发的快照。查询套件清单时无需加载框架或模型。

```bash
python3 benchmarks/catalog.py --json
python3 benchmarks/torch_compat/benchmark_cuda_models.py --list
```

## 配置环境

看板和数据库需要 Linux 上的 Python 3.10+。运行 CUDA 基准还需要 NVIDIA 驱动、兼容的 CUDA 工具链、`nvidia-smi`、Git、Bash、`flock` 和两个独立的 Python 环境。使用 Slurm 时需要 `sbatch` 和 `scontrol`。选择固定且干净的 Jittor checkout，测速期间保持只读。

```bash
export JITTOR_ROOT=/path/to/jittor
export TORCH_PYTHON=/path/to/pytorch-env/bin/python
export JITTOR_PYTHON=/path/to/jittor-env/bin/python
export BENCH_STATE_ROOT=/path/to/benchmark-state
export MODEL_ASSETS_ROOT=/path/to/model-assets
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
```

| 变量 | 用途 |
| --- | --- |
| `JITTOR_ROOT` | Jittor 源码与 Git 元数据。也可通过 `--jittor-root` 指定。 |
| `TORCH_PYTHON`、`JITTOR_PYTHON` | 独立的原生 PyTorch 和 Jittor 解释器。 |
| `BENCH_STATE_ROOT` | 保存原始结果、日志、JIT 缓存和取证。默认 `$XDG_STATE_HOME/jittor-benchmark` 或 `$HOME/.local/state/jittor-benchmark`。 |
| `MODEL_ASSETS_ROOT` | 按预设名组织的本地权重目录。默认 `$BENCH_STATE_ROOT/model-assets`。 |
| `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS` | 均设为 `4`，保持各路 CPU 并行度一致。 |

训练和 Wan 预设需要 [运行器参考](../runners/README.md) 中列出的数据和模型路径。Slurm 节点必须能读取 checkout、解释器和模型文件。

## 规划并运行 CUDA 基准

```bash
python3 runners/run_all_and_update.py --mode slurm --suite all --dry-run
runners/run_all.sh --mode slurm --suite all --rounds 2 --slurm-arg=--time=12:00:00
runners/run_all.sh --mode local --suite infer --cases resnet50 bert --gpus 0 --rounds 2
runners/run_all.sh --mode local --suite custom --cases gpt2-r1-b16,gpt2-r2-b16 --gpus 0,1
runners/run_all.sh --mode slurm --suite train --dry-run
runners/run_all.sh --mode slurm --suite slower --dry-run
runners/run_all.sh --mode slurm --suite failed --dry-run
```

`all` 包含全部 CUDA 预设。`infer` 与 `train` 按工作负载选择。`slower` 选择最新正式加速比不超过 1× 的预设。`failed` 选择最新运行失败、校验不通过、缺少权重或 PyTorch OOM 的预设。`custom` 要求输入预设名，其他套件也可以用 `--cases` 缩小范围，预设之间用空格或逗号分隔。`--rounds` 设置每个预设的独立轮数，默认 1 轮。

运行器按依赖环境和 GPU 卡数分组。Slurm 模式提交每个批次并等待结束。本地模式按 `--gpus` 或 `CUDA_VISIBLE_DEVICES` 的顺序使用 GPU，默认从索引 0 开始。每个完成的批次自动入库，结束时打印正式记录数量、几何平均加速比和匹配预设的耗时变化。批次异常时查看脚本打印的日志。`--git-commit` 可在本地提交数据更新。

### 测量规则

1. Slurm 下核对分配卡数与 GPU UUID，并验证 GPU 进程的作业 cgroup。本地使用专用机器或空闲 GPU。取证程序在执行前、执行中及退出后采样计算进程。
2. 每个作业使用独立的 `JITTOR_HOME` 和编译缓存，多卡作业按 rank 继续隔离。所有批次通过状态目录的 `first-jit.lock` 串行执行首次 JIT，各 rank 依次预热。比较预热后的稳态耗时，准备和编译时间单独记录。
3. PyTorch eager、PyTorch compiled 和 Jittor 使用相同的输入、初始状态、工作负载和精度。三路均须成功运行并产生正数耗时，PyTorch compiled 与 Jittor 均须通过相对 eager 的数值校验。正式加速比还需要 GPU 独占证明，并使用两路 PyTorch 中较快的一路作基准。
4. 记录完整 Jittor SHA 与工作树状态。比较提交时使用可比的 GPU、运行时版本和预设。看板标记含本地改动与未完成正式校验的记录。

## 启动并查询看板

启动看板时可以重复添加 `--lab "$LIVE_LAB"`，在内存中叠加新的原始结果。

```bash
python3 dashboard/server.py --db data/benchmark.db --port 18769
```

在另一个终端查询：

```bash
url=http://127.0.0.1:18769
curl --noproxy '*' -fsS "$url/api/results"
curl --noproxy '*' -fsS "$url/api/commits"
curl --noproxy '*' -fsS "$url/api/history?case=gpt2-r1-b16"
curl --noproxy '*' -fsS "$url/api/history?model=gpt2"
curl --noproxy '*' -fsS "$url/api/priorities"
read -r base_sha head_sha < <(curl --noproxy '*' -fsS "$url/api/commits" |
  python3 -c 'import json,sys; c=json.load(sys.stdin); print(c[-2]["sha"], c[-1]["sha"])')
curl --noproxy '*' -fsS "$url/api/compare?base=$base_sha&head=$head_sha"
```

`/api/results` 与原看板的 JSON 结构兼容。`/api/commits` 按时间排序，包含本次及累计指标。同一提交和预设有多份记录时，依次优先选择正式、干净、完成时间较晚的记录。累计统计沿用每个预设最近一份正式结果。Git 对象缺失时，用首次观测时间作为提交时间。`/api/history` 按具体预设追踪。按模型查询时，各卡数和批量分别返回。`/api/compare` 接受完整 SHA 或无歧义的前缀，包含任一提交测过的预设。耗时变化为负、加速比变化为正表示改善，正式校验状态会分别呈现。

在页面上编辑模型权重，也可以用本地 Host 和同源 Origin 发送 JSON。权重为零时移除自定义值。

```bash
curl --noproxy '*' -fsS -H "Origin: $url" -H 'Content-Type: application/json' \
  -d '{"model":"gpt2","weight":100}' "$url/api/priorities"
```

## 维护 SQLite 与 Git

```bash
export ARCHIVE_LAB=/path/to/archive-lab
export LIVE_LAB=/path/to/live-lab
python3 -m dashboard.db ingest --db data/benchmark.db --data-dir data \
  --lab "$ARCHIVE_LAB" --lab "$LIVE_LAB" --jittor-root "$JITTOR_ROOT" \
  --weights-file "$LIVE_LAB/_state/cuda-benchmark-dashboard/priorities.json"
python3 -m dashboard.db summary --db data/benchmark.db
python3 -m dashboard.db commits --db data/benchmark.db
python3 -m dashboard.db compare --db data/benchmark.db --base "$base_sha" --head "$head_sha"
python3 -m dashboard.db export --db data/benchmark.db --data-dir data
```

`--lab` 接受包含 `_state` 的目录或状态根目录。重复导入多个目录时保持原有顺序，可沿用既有运行 ID。用 `--weights-file` 导入原看板的权重。导入按运行 ID 和报告时间更新 SQLite，并导出有序 `runs.jsonl`、预设、权重、提交元数据和可用的基线进度。数据库与导出文件配对使用，写入通过数据目录加锁。

遇到 SQLite 合并冲突，先合并 `runs.jsonl` 和其他文本文件。每个运行 ID 保留一条完整的紧凑 JSON 记录。同一运行有多个快照时，以最新的为准。然后重建数据库并一同暂存。

```bash
python3 -m dashboard.db rebuild --db data/benchmark.db --data-dir data
python3 -m dashboard.db summary --db data/benchmark.db
git add data/benchmark.db data/*.json data/runs.jsonl
git diff --cached --stat
```

导入和重建使用 DELETE 日志模式与 VACUUM。如果导出曾中断，提交前重新执行 `export`。Git 追踪精简后的快照。GPU 取证、日志、权重文件、缓存和 SQLite 临时日志存放在外部或忽略的状态目录。

## 验证

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python3 -m pytest -q tests/
node --test tests/results.test.mjs
python3 benchmarks/catalog.py --json
runners/run_all.sh --suite all --dry-run
```
