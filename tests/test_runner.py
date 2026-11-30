"""CUDA lane planning and one-click ingestion without a physical GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys

from dashboard import db, history
from runners import run_all_and_update as runner

from test_db import raw_result, source_repo


def test_full_plan_matches_cuda_harness_and_supports_rounds():
    catalog = db.read_file(db.DEFAULT_DATA / "catalog.json")
    lane_names = set()
    planned = set()
    for lane in runner.plan_lanes(catalog):
        assert lane.name not in lane_names
        lane_names.add(lane.name)
        assert lane.ranks in {1, 2}
        assert not planned.intersection(lane.cases)
        planned.update(lane.cases)
    assert len(planned) == 181
    entry = runner.REPO / "benchmarks/torch_compat/benchmark_cuda_models.py"
    inventory = subprocess.check_output([sys.executable, "-S", str(entry), "--list"], text=True)
    assert planned == {line.split()[1] for line in inventory.splitlines()}
    assert {"train-cv-r2", "train-nlp-r1", "infer-wan-r1", "ops-r1", "runtime-r1"} <= lane_names
    reg = runner.REPO / "benchmarks/torch_compat/preset_registry.py"
    subprocess.run([sys.executable, "-S", str(reg), "--check-catalog"], check=True)
    lane = runner.Lane("test-r2", "train-cv", 2, ("model",))
    output = Path("/tmp/cuda test")
    slurm = runner.launcher("slurm", ["--partition=test"], runner.REPO, lane, output, 3)
    assert {"--wait", "--gres=gpu:2", "--partition=test"}.issubset(slurm)
    assert slurm[-4:] == ["train-cv", "3", "2", "model"]
    assert runner.launcher("local", [], runner.REPO, lane, output, 3)[0] == "bash"


def test_filtered_selection_uses_latest_dashboard_status():
    catalog = db.read_file(db.DEFAULT_DATA / "catalog.json")
    cases = runner.case_names(["resnet50, gpt2-r1-b16", "resnet50"])
    assert [p["case"] for p in runner.select_presets(catalog, {}, "train", cases)] == ["gpt2-r1-b16"]
    older = {"resnet50": {"official": {"speedup": 0.9}},
             "gpt2-r1-b16": {"official": None, "modes": {"eager": {"status": "failed"}}}}
    assert [p["case"] for p in runner.select_presets(catalog, older, "slower", set())] == ["resnet50"]
    assert [p["case"] for p in runner.select_presets(catalog, older, "failed", set())] == ["gpt2-r1-b16"]


    ops = runner.select_presets(catalog, {}, "ops", set())
    assert len(ops) == 29 and {p["group"] for p in ops} == {"ops", "runtime"}
    graphics = runner.select_presets(catalog, {}, "graphics", set())
    assert len(graphics) == 14 and {p["group"] for p in graphics} == {"graphics"}


def test_dry_run_has_no_state_or_database_writes(source_repo, tmp_path):
    repo, sha = source_repo
    state = tmp_path / "state"
    data = tmp_path / "created-only-by-real-run"
    result = subprocess.run([
        sys.executable, str(runner.REPO / "runners/run_all_and_update.py"), "--dry-run",
        "--jittor-root", str(repo), "--mode", "local", "--suite", "custom",
        "--cases", "resnet50,gpt2-r2-b16", "--state-root", str(state), "--data-dir", str(data), "--rounds", "2",
    ], capture_output=True, text=True, check=True)
    assert sha in result.stdout and "2 presets · 2 lanes · 2 round(s)" in result.stdout
    assert "infer-r1" in result.stdout and "train-nlp-r2" in result.stdout
    opinfo_dry = subprocess.run([
        sys.executable, str(runner.REPO / "runners/run_all_and_update.py"), "--dry-run",
        "--jittor-root", str(repo), "--mode", "local", "--suite", "opinfo",
        "--opinfo-scale", "tiny", "--state-root", str(state), "--data-dir", str(data),
    ], capture_output=True, text=True, check=True)
    assert "bench_opinfo.py" in opinfo_dry.stdout and "--scale tiny" in opinfo_dry.stdout
    assert not state.exists() and not data.exists()


def test_one_click_local_ingest_has_gpu_proof_and_source_sha(source_repo, tmp_path):
    repo, sha = source_repo
    work = tmp_path / "state"
    data = tmp_path / "data"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gpu = bin_dir / "nvidia-smi"
    gpu.write_text('#!/bin/bash\nif [[ "$1" == --query-gpu=* ]]; then\n  echo "0, GPU-test, Test GPU, 1, 24564"\nfi\n')
    gpu.chmod(0o755)
    program = bin_dir / "benchmark-python"
    sample = json.dumps(raw_result(sha, {"resnet50": 1}))
    program.write_text(f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys
if sys.argv[1] != '-c':
    path = Path(sys.argv[sys.argv.index('--output-dir') + 1])
    assert os.environ['BENCHMARK_SOURCE_SHA'] == {sha!r}
    result = json.loads({sample!r})
    result['meta'].pop('gpu_exclusivity')
    (path / 'results.json').write_text(json.dumps(result))
""")
    program.chmod(0o755)
    env = {**os.environ, "TORCH_PYTHON": str(program), "JITTOR_PYTHON": str(program),
           "BENCH_ORCHESTRATOR_PYTHON": sys.executable,
           "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"]}
    env.pop("SLURM_JOB_ID", None)
    result = subprocess.run([
        str(runner.REPO / "runners/run_all.sh"), "--mode", "local", "--jittor-root", str(repo),
        "--gpus", "0", "--suite", "custom", "--cases", "resnet50", "--state-root", str(work), "--data-dir", str(data),
    ], env=env, capture_output=True, text=True, check=True)
    assert "Ingested 1 run(s)." in result.stdout
    assert "Before: 0 official" in result.stdout and "After: 1 official, 1 faster" in result.stdout
    with db.connect(data / "benchmark.db") as conn:
        row = history.latest_rows(db.get_runs(conn))["resnet50"]
        assert row["sha"] == sha and row["gpu_exclusive"] and row["official"]["speedup"] == 2
        assert db.get_commits(conn)[0]["subject"] == "CUDA test baseline"
    assert len((data / "runs.jsonl").read_text().splitlines()) == 1
    assert list(work.rglob("warm-rank0.log.try-1"))
    evidence_path, = work.rglob("*-gpu-evidence.json")
    assert db.read_file(evidence_path)["gpu_uuids"] == ["GPU-test"]
