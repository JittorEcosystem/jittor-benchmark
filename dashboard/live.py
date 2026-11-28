"""Read and compact raw CUDA benchmark results using the live dashboard format."""

from functools import lru_cache
import json
from pathlib import Path

from .priorities import official_comparison


RESULT_PATTERNS = (
    "cuda-ecosystem-benchmark/*/*/results.json",
    "wan22-benchmark/*/results.json",
    "wan22-benchmark/*/*/results.json",
)


@lru_cache(maxsize=128)
def cached_json(path, mtime_ns):
    with path.open() as stream:
        return json.load(stream)


def read_json(path):
    return cached_json(path, path.stat().st_mtime_ns)


def run_mode(row):
    if row["runtime"] == "jittor":
        return f"jittor_{row['jittor_mode']}" if row.get("jittor_mode") else "jittor"
    return row.get("torch_mode") or "eager"


def worker_error(path):
    files = [path / "worker.log", path / "rank0" / "worker.log"]
    for file in files:
        try:
            with file.open("rb") as stream:
                stream.seek(max(0, file.stat().st_size - 6000))
                lines = stream.read().decode(errors="replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if line and not line.startswith((" ", "Traceback")) and ("Error:" in line or "Exception:" in line):
                return line[:350]
    return None


def worker_finished_at(directory, ranks):
    worker = directory / "rank0" if ranks and ranks > 1 else directory
    for path in (worker / "result.json", worker / "worker.log", worker):
        try:
            return path.stat().st_mtime
        except OSError:
            continue
    return None


def _is_oom(status, error):
    if status == "oom":
        return True
    if not error:
        return False
    lower = str(error).lower()
    return "outofmemoryerror" in lower or "cuda out of memory" in lower or "out of memory" in lower


def _extract_spec(row, specification):
    cfg = row.get("config")
    if not isinstance(cfg, dict):
        cfg = {}
    spec = {}
    dtype = row.get("dtype") or cfg.get("dtype") or specification.get("dtype")
    if dtype:
        spec["dtype"] = str(dtype)
    batch = row.get("batch") or cfg.get("batch") or cfg.get("batch_size")
    shape = row.get("shape") or specification.get("shape")
    if batch is None and isinstance(shape, (list, tuple)) and len(shape) >= 2:
        if len(shape) == 4 or (len(shape) in (2, 3) and specification.get("group") in ("nlp", "audio", "multimodal", "graph-time")):
            batch = shape[0]
    if isinstance(batch, int) and batch > 0:
        spec["batch_size"] = batch
    if isinstance(shape, (list, tuple)) and shape:
        if len(shape) == 4:
            spec["resolution"] = f"{shape[-2]}×{shape[-1]}"
        elif len(shape) == 3 and specification.get("group") == "cv":
            spec["resolution"] = f"{shape[-2]}×{shape[-1]}"
        elif len(shape) == 2 and specification.get("group") in ("cv", "multimodal") and shape[0] >= 64 and shape[1] >= 64:
            spec["resolution"] = f"{shape[0]}×{shape[1]}"
        elif len(shape) == 2 and specification.get("group") == "nlp":
            spec["seq_len"] = shape[-1]
        elif len(shape) == 3 and specification.get("group") == "graph-time":
            spec["seq_len"] = shape[1]
    for key, target in (("image_size", "resolution"), ("height", "height"), ("width", "width"),
                        ("seq_len", "seq_len"), ("seq", "seq_len"), ("prompt_len", "prompt_len"),
                        ("prompt_tokens", "prompt_len"), ("decode_steps", "decode_steps"),
                        ("decode_tokens", "decode_steps"), ("max_new_tokens", "decode_steps"),
                        ("steps", "steps"), ("frames", "frames")):
        val = cfg.get(key) if key in cfg else row.get(key)
        if val is not None and target not in spec:
            spec[target] = val
    if "height" in spec and "width" in spec and "resolution" not in spec:
        spec["resolution"] = f"{spec.pop('height')}×{spec.pop('width')}"
    return spec


def compact_run(path, state, document, workspace, catalog):
    directory = path.parent.resolve()
    identifier = str(directory.relative_to(state))
    if workspace and not identifier.startswith("cuda-ecosystem-benchmark/standalone-"):
        identifier = f"workspace/{identifier}"
    pairs = {(row["case"], row["round"]): row for row in document.get("comparisons", ())
             if row["case"] in catalog}
    meta = document.get("meta", {})
    proof = meta.get("gpu_exclusivity") or {}
    gpu_exclusive = bool(proof.get("verified") is True and proof.get("gpu_uuids")
                         and (proof.get("slurm_job_id") or proof.get("exclusive_mode") == "login-node-idle"))
    cases = {}
    for row in document["runs"]:
        if row["case"] not in catalog:
            continue
        key = row["case"], row["round"]
        comparison = pairs.get(key, {})
        specification = catalog[row["case"]]
        entry = cases.setdefault(key, {
            "case": key[0],
            "gpu_exclusive": gpu_exclusive,
            "round": key[1],
            "workload_mode": specification["workload_mode"],
            "ranks": specification.get("ranks"),
            "statistic": comparison.get("statistic", "mean" if row.get("kind") == "training" else "median"),
            "baseline": comparison.get("torch_baseline_mode"),
            "baseline_ms": comparison.get("torch_baseline_ms"),
            "ratio": comparison.get("jittor_over_torch"),
            "parity": comparison.get("parity"),
            "compiled_parity": comparison.get("torch_compile_check", {}).get("comparable"),
            "jittor_selected_mode": comparison.get("jittor_selected_mode"),
            "spec": {},
            "strategy": None,
            "modes": {},
        })
        spec_info = _extract_spec(row, specification)
        for sk, sv in spec_info.items():
            entry["spec"].setdefault(sk, sv)
        if specification["workload_mode"] == "train":
            batch = row.get("batch") or (row.get("config") or {}).get("batch")
            if isinstance(batch, int) and batch > 0:
                entry["batch_per_gpu"] = batch
            if row.get("strategy"):
                entry["strategy"] = row["strategy"]
            elif not entry["strategy"] and (specification.get("ranks") or 1) > 1:
                entry["strategy"] = "DDP"
        mode = run_mode(row)
        elapsed = row.get(f"{entry['statistic']}_s")
        stored = row.get("directory")
        worker_dir = Path(stored).resolve() if stored else directory
        if stored and worker_dir.is_relative_to(directory):
            finished_at = worker_finished_at(worker_dir, row.get("ranks"))
            if finished_at is not None:
                entry["finished_at"] = max(entry.get("finished_at", 0), finished_at)
        error = row.get("error")
        status = row["status"]
        if status == "failed" and worker_dir.is_relative_to(directory):
            error = worker_error(worker_dir) or error
        if _is_oom(status, error):
            status = "oom"
        check = (comparison.get("torch_compile_check", {}) if mode == "compiled"
                 else comparison.get("jittor_checks", {}).get(mode, {}))
        warmups = row.get("warmups") or ()
        compile_warmup_s = row.get("compile_warmup_s")
        if compile_warmup_s is None and warmups:
            compile_warmup_s = sum(w.get("total_s", 0.0) for w in warmups if isinstance(w, dict))
        peak_vram_gb = row.get("peak_vram_gb")
        if peak_vram_gb is None and row.get("peak_memory_bytes"):
            peak_vram_gb = round(row["peak_memory_bytes"] / (1024 ** 3), 4)
        entry["modes"][mode] = {
            "status": status, "ms": elapsed * 1000 if elapsed is not None else None,
            "execution": row.get("execution"), "error": error,
            "gpu": row.get("gpu"), "graphs": row.get("native_compile", {}).get("graphs"),
            "peak_vram_gb": peak_vram_gb,
            "compile_warmup_s": round(compile_warmup_s, 3) if compile_warmup_s is not None else None,
            "setup_s": round(row["setup_s"], 3) if isinstance(row.get("setup_s"), (int, float)) else None,
            "comparable": check.get("comparable"),
            "parity": check.get("parity"),
            "parity_details": check or None,
        }
        ranks = row.get("rank_results") or ()
        runtime_info = ranks[0] if ranks else row
        versions = row.get("versions") or runtime_info.get("versions") or {}
        if row["runtime"] == "torch":
            tver = row.get("torch_version") or runtime_info.get("torch_version") or row.get("torch") or versions.get("torch")
            if tver:
                entry["torch_version"] = tver
        if row["runtime"] == "jittor":
            entry["sha"] = row.get("jittor_sha") or runtime_info.get("jittor_sha")
            entry["dirty"] = bool(entry.get("dirty") or row.get("jittor_dirty")
                                  or any(rank.get("jittor_dirty") for rank in ranks))
            jver = row.get("jittor_version") or runtime_info.get("jittor_version") or versions.get("jittor")
            jcuda = row.get("jittor_cuda_version") or runtime_info.get("jittor_cuda_version") or versions.get("cuda")
            if jver:
                entry["jittor_version"] = jver
            if jcuda:
                entry["jittor_cuda_version"] = jcuda
    for item in cases.values():
        modes = item["modes"]
        selected = item["jittor_selected_mode"]
        if "jittor" not in modes:
            for mode in (selected, "jittor_compiled", "jittor_eager"):
                if mode in modes:
                    modes["jittor"] = modes[mode]
                    break
        # Archived pairs used the eager reference. Their ratios remain available
        # only when a selected run has a compiled record to resolve the baseline.
        if not {"eager", "compiled"} <= item["modes"].keys():
            item["ratio"] = None
        elif item["parity"] is False:
            item["ratio"] = None
        item["official"] = official_comparison(item)
    current = meta.get("current")
    if current and current.get("case") not in catalog:
        current = None
    if current and meta.get("pid") and not Path(f"/proc/{int(meta['pid'])}").exists():
        current = None
    run_torch_ver = meta.get("torch_version")
    run_jittor_ver = meta.get("jittor_version")
    run_jittor_cuda = meta.get("jittor_cuda_version")
    for item in cases.values():
        if not run_torch_ver and item.get("torch_version"):
            run_torch_ver = item["torch_version"]
        if not run_jittor_ver and item.get("jittor_version"):
            run_jittor_ver = item["jittor_version"]
        if not run_jittor_cuda and item.get("jittor_cuda_version"):
            run_jittor_cuda = item["jittor_cuda_version"]
    return {
        "id": identifier, "name": directory.name, "updated": path.stat().st_mtime,
        "cases": list(cases.values()),
        "state": meta.get("state"), "current": current,
        "planned_rounds": meta.get("planned_rounds") or {},
        "planned": [case for case in (meta.get("planned") or ()) if case in catalog],
        "finished_cases": len({case for case, _round in pairs}),
        "versions": {
            "torch": run_torch_ver,
            "jittor": run_jittor_ver,
            "jittor_cuda": run_jittor_cuda,
        },
    }


def baseline_progress(states, workspaces, runs):
    for state, workspace in zip(states, workspaces):
        root = state / "cuda-ecosystem-benchmark"
        plans = sorted(root.glob("*/baseline-matrix.json"), reverse=True)
        if not plans:
            continue
        plan_path = plans[0]
        plan = read_json(plan_path)
        prefix = str(plan_path.parent.relative_to(state))
        if workspace:
            prefix = f"workspace/{prefix}"
        tracked = {run["name"]: run for run in runs if run["id"].startswith(prefix + "/")}
        batches = [("bootstrap", plan["bootstrap"])]
        batches.extend((batch["name"], batch["cases"])
                       for lane in plan["lanes"].values() for batch in lane)
        return {
            "sha": (plan_path.parent / "bootstrap.sha").read_text().strip(),
            "total": sum(len(cases) for _, cases in batches),
            "finished": sum(tracked.get(name, {}).get("finished_cases", 0) for name, _ in batches),
            "not_started": sum(len(cases) for name, cases in batches if name not in tracked),
            "run_ids": [tracked[name]["id"] for name, _ in batches if name in tracked],
        }
    return None


def state_directories(labs):
    """Accept a lab containing _state or an explicit benchmark state root."""
    states = []
    for lab in labs:
        lab = lab.expanduser().resolve(strict=True)
        state = (lab / "_state").resolve() if (lab / "_state").is_dir() else lab
        if not state.is_dir():
            raise NotADirectoryError(state)
        if state not in states:
            states.append(state)
    return states


def ordered_runs(runs):
    return sorted(runs, key=lambda run: (-run["updated"], run["id"]))


def merge_runs(saved, incoming):
    merged = {run["id"]: run for run in saved}
    for run in incoming:
        existing = merged.get(run["id"])
        if existing is None or run["updated"] >= existing["updated"]:
            merged[run["id"]] = run
    return ordered_runs(merged.values())


def snapshot(states, catalog, known_run_ids=()):
    catalog_by_case = {item["case"]: item for item in catalog}
    known_run_ids = set(known_run_ids)
    workspaces = []
    runs = []
    for index, state in enumerate(states):
        results = {path.resolve() for pattern in RESULT_PATTERNS for path in state.glob(pattern)}
        results = {path for path in results if path.is_relative_to(state)}
        ids = {str(path.parent.relative_to(state)) for path in results
               if not str(path.parent.relative_to(state)).startswith("cuda-ecosystem-benchmark/standalone-")}
        plain_matches = sum(key in known_run_ids for key in ids)
        workspace_matches = sum(f"workspace/{key}" in known_run_ids for key in ids)
        # Reuse IDs even when a previously imported lab is served on its own.
        workspace = index > 0 if plain_matches == workspace_matches else workspace_matches > plain_matches
        workspaces.append(workspace)
        for path in sorted(results):
            try:
                data = read_json(path)
                if isinstance(data.get("runs"), list):
                    runs.append(compact_run(path, state, data, workspace=workspace,
                                            catalog=catalog_by_case))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                # A historical or incomplete run must not hide unrelated runs.
                continue
    runs = merge_runs([], runs)
    return {"catalog": catalog, "runs": runs, "baseline_progress": baseline_progress(states, workspaces, runs)}
