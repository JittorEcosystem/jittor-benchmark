#!/usr/bin/env python3
"""Run CUDA benchmark presets, ingest their results, and report speed changes."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
if __package__ in ("", None):
    sys.path.insert(0, str(REPO))

from benchmarks.torch_compat.training_cases import TRAINING_CASES
from dashboard import db, history, live


SUITES = ("all", "infer", "train", "ops", "graphics", "opinfo", "slower", "failed", "custom")
OPERATOR_GROUPS = frozenset(("ops", "runtime"))
FAILURES = {"assets", "failed", "mismatch", "torch-oom"}
LIBRARY_LANES = {"dinov3": "deps457", "gemma4": "deps550", "sam2": "sam2", "sam2-large": "sam2"}


@dataclass(frozen=True)
class Lane:
    name: str
    environment: str
    ranks: int
    cases: tuple[str, ...]


def case_names(values):
    return {case for group in values for case in group.replace(",", " ").split()}


def select_presets(catalog, latest, suite, cases):
    known = {preset["case"] for preset in catalog}
    if unknown := sorted(cases - known):
        raise ValueError("Unknown CUDA preset(s): " + ", ".join(unknown))
    if suite == "custom" and not cases:
        raise ValueError("--suite custom requires --cases")
    selected = []
    for preset in catalog:
        case = preset["case"]
        if cases and case not in cases:
            continue
        if suite == "ops" and preset.get("group") not in OPERATOR_GROUPS:
            continue
        if suite == "graphics" and preset.get("group") != "graphics":
            continue
        if suite in ("infer", "train") and preset["workload_mode"] != suite:
            continue
        row = latest.get(case)
        if suite == "slower" and (not row or (row["official"] or {}).get("speedup", float("inf")) > 1):
            continue
        if suite == "failed" and (not row or history.result_state(row) not in FAILURES):
            continue
        selected.append(preset)
    return selected


def plan_lanes(presets):
    groups = defaultdict(list)
    for preset in presets:
        case = preset["case"]
        group = preset.get("group")
        mode = preset["workload_mode"]
        ranks = preset.get("ranks") or 1
        if group in OPERATOR_GROUPS:
            lane_key = (group, "default", ranks)
        elif mode == "train":
            environment = f"train-{TRAINING_CASES[case][0]}" if case in TRAINING_CASES else "default"
            lane_key = (mode, environment, ranks)
        else:
            environment = LIBRARY_LANES.get(case, "default")
            if group == "wan":
                environment = "wan" if case.startswith("ti2v-") else case
            lane_key = (mode, environment, ranks)
        groups[lane_key].append(case)
    return [
        Lane("-".join(part for part in (kind, environment.removeprefix("train-") if environment != "default" else "",
                                       f"r{ranks}") if part),
             environment, ranks, tuple(cases))
        for (kind, environment, ranks), cases in groups.items()
    ]


def git(*args, root=REPO, capture=True, check=True):
    return subprocess.run(["git", "-C", str(root), *args], check=check, text=True,
                          stdout=subprocess.PIPE if capture else None,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def source_sha(root):
    if not (root / "python/jittor/__init__.py").is_file():
        raise ValueError("--jittor-root must point to a Jittor source checkout")
    if Path(git("rev-parse", "--show-toplevel", root=root).stdout.strip()).resolve() != root:
        raise ValueError("--jittor-root must be the root of the Jittor Git checkout")
    return git("rev-parse", "HEAD", root=root).stdout.strip()


def launcher(mode, slurm_args, bench_root, lane, output, rounds):
    script = str(bench_root / "runners/sweep_cuda_slurm.sbatch")
    args = [script, str(output), lane.environment, str(rounds), str(lane.ranks), *lane.cases]
    if mode == "slurm":
        return [
            "sbatch", "--parsable", "--wait", "--export=ALL", f"--gres=gpu:{lane.ranks}",
            f"--job-name=jittor-{lane.name}", f"--output={output / 'slurm.log'}",
            f"--error={output / 'slurm.log'}", *slurm_args, *args,
        ]
    return ["bash", *args]


def job_environment(args, sha):
    env = dict(os.environ)
    env.update(BENCH_ROOT=str(REPO), BENCH_STATE_ROOT=str(args.state_root), JITTOR_ROOT=str(args.jittor_root),
               TORCH_PYTHON=args.torch_python, JITTOR_PYTHON=args.jittor_python,
               BENCH_ORCHESTRATOR_PYTHON=sys.executable, BENCH_EXPECTED_SHA=sha)
    return env


def run_lane(command, env, output, catalog, state_root, mode):
    output.mkdir(parents=True, exist_ok=False)
    log = output / ("slurm.log" if mode == "slurm" else "local.log")
    print(f"Log {log}", flush=True)
    if mode == "slurm":
        completed = subprocess.run(command, env=env, cwd=REPO)
    else:
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, env=env, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    result = output / "results.json"
    if not result.is_file():
        return None, completed.returncode
    document = live.read_json(result)
    if document.get("meta", {}).get("state") not in {"completed", "completed-with-issues"}:
        return None, completed.returncode
    return live.compact_run(result, state_root, document, workspace=False, catalog=catalog), completed.returncode


def speed_delta(presets, before, measured):
    after = {**before, **measured}
    totals = [(label, history.summary(rows.values())) for label, rows in (("Before", before), ("After", after))]
    for label, result in totals:
        geomean = result["geomean_speedup"]
        geo_text = f"{geomean:.6f}x" if geomean else "—"
        print(f"{label}: {result['official_count']} official, {result['faster']} faster, "
              f"{result['slower']} slower or tied, geomean {geo_text}")
    pairs, counts = history.compare_rows(before, measured, (p["case"] for p in presets))
    print(f"Jittor latency: {counts['improved']} improved, {counts['regressed']} regressed, "
          f"{counts['unchanged']} unchanged, {counts['unavailable']} without two timings "
          f"({counts['official_pairs']} official pairs).")
    for row in pairs:
        delta = row["jittor_ms_delta_pct"]
        if delta is not None:
            speedup = row["jittor_speedup_change_pct"]
            speedup_text = f", vs PyTorch {speedup:+.2f}%" if speedup is not None else ""
            confidence = "" if row["base_official"] and row["head_official"] else " (provisional)"
            print(f"  {row['case']}: {row['base_jittor_ms']:.3f} → {row['head_jittor_ms']:.3f} ms "
                  f"({delta:+.2f}%{speedup_text}){confidence}")


def git_commit(path, data_dir, sha):
    with db.write_lock(data_dir):
        candidates = [path, *(data_dir / name for name in (*db.DATA_FILES, *db.OPTIONAL_DATA_FILES))]
        names = [file.relative_to(REPO).as_posix() for file in candidates]
        tracked = set(git("ls-files", "--", *names).stdout.splitlines())
        paths = [name for name, file in zip(names, candidates) if name in tracked or file.is_file()]
        git("add", "-A", "--", *paths)
        changes = git("diff", "--cached", "--quiet", "--", *paths, check=False).returncode
        if changes == 1:
            git("commit", "--only", "-m", f"Record CUDA benchmarks for Jittor {sha[:9]}", "--", *paths, capture=False)
        elif changes:
            raise ValueError("Could not check staged benchmark files")
        else:
            print("Benchmark data has no changes to commit")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jittor-root", type=Path, default=os.environ.get("JITTOR_ROOT", REPO.parent / "jittor"))
    parser.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON") or os.environ.get("REAL_TORCH_PYTHON"))
    parser.add_argument("--jittor-python", default=os.environ.get("JITTOR_PYTHON", sys.executable))
    parser.add_argument("--state-root", type=Path, default=os.environ.get("BENCH_STATE_ROOT") or (
        Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "jittor-benchmark"))
    parser.add_argument("--db", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="all")
    parser.add_argument("--cases", action="extend", nargs="+", default=[], help="space- or comma-separated preset IDs")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--mode", choices=("slurm", "local"), default="slurm")
    parser.add_argument("--gpus", help="local GPU indices or UUIDs (comma-separated)")
    parser.add_argument("--slurm-arg", action="append", default=[], help="additional sbatch option, e.g. --slurm-arg=--time=08:00:00")
    parser.add_argument("--opinfo-scale", choices=("tiny", "medium", "large"), default="medium")
    parser.add_argument("--opinfo-dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--opinfo-domains", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--git-commit", action="store_true")
    args = parser.parse_args(argv)
    args.data_dir = (args.data_dir or (args.db.parent if args.db else db.DEFAULT_DATA)).expanduser().resolve()
    args.db = (args.db or args.data_dir / "benchmark.db").expanduser().resolve()
    args.jittor_root = args.jittor_root.expanduser().resolve()
    args.state_root = args.state_root.expanduser().resolve()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.gpus and args.mode != "local":
        parser.error("--gpus is for --mode local")
    if args.slurm_arg and args.mode != "slurm":
        parser.error("--slurm-arg is for --mode slurm")
    if args.state_root.is_relative_to(args.jittor_root):
        parser.error("--state-root must be outside the Jittor source checkout")
    if args.git_commit and not all(path.is_relative_to(REPO) for path in (args.db, args.data_dir)):
        parser.error("--git-commit requires data files inside the benchmark repository")
    return parser, args


def execute_opinfo(args):
    from hashlib import sha256

    sha = source_sha(args.jittor_root)
    label = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{sha[:9]}-{uuid4().hex[:8]}"
    output = args.state_root / "bench-opinfo" / f"standalone-{label}"

    def build_command(torch_py, jittor_py):
        bench_cmd = [
            sys.executable, "-u", str(REPO / "benchmarks/torch_compat/bench_opinfo.py"),
            "--jittor-root", str(args.jittor_root),
            "--torch-python", torch_py or "",
            "--jittor-python", jittor_py,
            "--device", "cuda", "--dtype", args.opinfo_dtype, "--scale", args.opinfo_scale,
            "--out", str(output), "--state", str(output / "cache"),
            "--run-id", f"opinfo-cuda-{args.opinfo_dtype}-{args.opinfo_scale}-{sha[:9]}-{label[:15]}",
        ]
        if args.opinfo_domains:
            bench_cmd += ["--domains", args.opinfo_domains]
        wrapped = [sys.executable, "-u", str(REPO / "runners/run_with_gpu_evidence.py"), str(output), *bench_cmd]
        if args.mode == "slurm":
            return [
                "sbatch", "--parsable", "--wait", "--export=ALL", "--gres=gpu:1",
                "--job-name=jittor-opinfo", f"--output={output / 'slurm.log'}",
                f"--error={output / 'slurm.log'}", *args.slurm_arg,
                "--wrap", shlex.join(wrapped),
            ]
        return wrapped

    preview = build_command(args.torch_python, args.jittor_python)
    print(f"Jittor {sha} · {args.mode} · opinfo ({args.opinfo_dtype}, {args.opinfo_scale})")
    print(f"opinfo: {shlex.join(preview)}", flush=True)
    if args.dry_run:
        print(f"Dry run. Finished results would update {args.db} and {args.data_dir}.")
        return 0
    for key in ("torch_python", "jittor_python"):
        interpreter = getattr(args, key)
        if not interpreter or not shutil.which(interpreter):
            raise ValueError(f"Set --{key.replace('_', '-')} to a runnable interpreter")
        setattr(args, key, str(Path(shutil.which(interpreter)).absolute()))
    if args.mode == "slurm" and not shutil.which("sbatch"):
        raise ValueError("--mode slurm requires sbatch")
    command = build_command(args.torch_python, args.jittor_python)
    output.mkdir(parents=True, exist_ok=False)
    patch = subprocess.check_output(["git", "-C", str(args.jittor_root), "diff", "--binary", "HEAD"])
    env = job_environment(args, sha)
    env["BENCHMARK_SOURCE_SHA"] = sha
    env["BENCHMARK_DIFF_SHA256"] = sha256(patch).hexdigest()
    env["BENCH_EXPECTED_GPUS"] = "1"
    if args.mode == "local":
        env["CUDA_VISIBLE_DEVICES"] = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        env["ALLOW_LOGIN_NODE_EXCLUSIVE"] = "1"
    completed = subprocess.run(command, env=env, cwd=REPO)
    result_file = output / "opinfo_results.json"
    if not result_file.is_file():
        print(f"opinfo finished without results (exit {completed.returncode}).", file=sys.stderr)
        return 1
    db.ingest_opinfo_file(args.db, args.data_dir, result_file, jittor_root=args.jittor_root)
    print(f"Ingested OpInfo results from {result_file} into {args.db}")
    if args.git_commit:
        git_commit(args.db, args.data_dir, sha)
    return int(bool(completed.returncode))


def execute(args):
    if args.suite == "opinfo":
        return execute_opinfo(args)
    catalog = db.load_catalog(args.db, args.data_dir)
    latest = {}
    if args.db.is_file():
        with db.connect(args.db) as conn:
            latest = history.latest_rows(db.get_runs(conn))
    presets = select_presets(catalog, latest, args.suite, case_names(args.cases))
    lanes = plan_lanes(presets)
    if not lanes:
        print("No presets match the selection.")
        return 0
    sha = source_sha(args.jittor_root)
    label = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{sha[:9]}-{uuid4().hex[:8]}"
    root = args.state_root / "cuda-ecosystem-benchmark" / f"standalone-{label}"
    print(f"Jittor {sha} · {args.mode} · {len(presets)} presets · {len(lanes)} lanes · {args.rounds} round(s)")
    plan = []
    for lane in lanes:
        output = root / lane.name
        command = launcher(args.mode, args.slurm_arg, REPO, lane, output, args.rounds)
        plan.append((lane, command, output))
        print(f"{lane.name} ({len(lane.cases)} presets, {lane.ranks} GPU(s)): {shlex.join(command)}", flush=True)
    if args.dry_run:
        print(f"Dry run. Finished results would update {args.db} and {args.data_dir}.")
        return 0

    for key in ("torch_python", "jittor_python"):
        interpreter = getattr(args, key)
        if not interpreter or not shutil.which(interpreter):
            raise ValueError(f"Set --{key.replace('_', '-')} to a runnable interpreter")
        # Keep the venv executable path without resolving its Python symlink.
        setattr(args, key, str(Path(shutil.which(interpreter)).absolute()))
    if args.mode == "slurm" and not shutil.which("sbatch"):
        raise ValueError("--mode slurm requires sbatch")
    env = job_environment(args, sha)
    local = args.mode == "local"
    devices = []
    if local:
        visible = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            visible = ",".join(str(rank) for rank in range(max(lane.ranks for lane in lanes)))
        devices = [value.strip() for value in visible.split(",") if value.strip()]
        if len(set(devices)) != len(devices) or len(devices) < max(lane.ranks for lane in lanes):
            raise ValueError("Supply distinct local GPU indices or UUIDs for the largest lane")
        env["ALLOW_LOGIN_NODE_EXCLUSIVE"] = "1"
    by_case = {preset["case"]: preset for preset in catalog}
    ingested = []
    failures = 0
    for lane, command, output in plan:
        if local:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:lane.ranks])
        run, status = run_lane(command, env, output, by_case, args.state_root, args.mode)
        if run is not None:
            db.ingest_runs(args.db, args.data_dir, [run], jittor_root=args.jittor_root)
            ingested.append(run)
        if status or run is None:
            failures += 1
            print(f"{lane.name} finished with issues (exit {status}, {'ingested' if run else 'no completed results'}).",
                  file=sys.stderr)
    before = {preset["case"]: latest[preset["case"]] for preset in presets if preset["case"] in latest}
    print(f"Ingested {len(ingested)} run(s).")
    speed_delta(presets, before, history.latest_rows(live.ordered_runs(ingested)))
    if args.git_commit and ingested:
        git_commit(args.db, args.data_dir, sha)
    return int(bool(failures))


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        return execute(args)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
