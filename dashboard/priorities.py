"""Store model weights and select the highest unfinished weight group."""

from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile


def official_comparison(row):
    if row["gpu_exclusive"] is not True:
        return None

    modes = row["modes"]
    required = ("eager", "compiled", "jittor")
    if any(modes.get(name, {}).get("status") != "ok" for name in required):
        return None
    times = {name: modes[name].get("ms") for name in required}
    if any(type(value) not in (int, float) or not 0 < value <= sys.float_info.max
           for value in times.values()):
        return None
    if any(modes[name].get("comparable") is not True or modes[name].get("parity") is not True
           for name in ("compiled", "jittor")):
        return None
    baseline = min(("eager", "compiled"), key=times.__getitem__)
    speedup = times[baseline] / times["jittor"]
    if not math.isfinite(speedup) or speedup <= 0:
        return None
    return {"baseline": baseline, "baseline_ms": times[baseline], "speedup": speedup}


def paired_comparison(row):
    """Two-way verified comparison for platforms without torch.compile (e.g. Ascend torch_npu)."""
    if row.get("gpu_exclusive") is not True:
        return None
    modes = row.get("modes") or {}
    if any(modes.get(name, {}).get("status") != "ok" for name in ("eager", "jittor")):
        return None
    t_ms = modes["eager"].get("ms")
    j_ms = modes["jittor"].get("ms")
    if any(type(value) not in (int, float) or not 0 < value <= sys.float_info.max
           for value in (t_ms, j_ms)):
        return None
    if modes["jittor"].get("comparable") is not True or modes["jittor"].get("parity") is not True:
        return None
    speedup = t_ms / j_ms
    if not math.isfinite(speedup) or speedup <= 0:
        return None
    return {"baseline": "eager", "baseline_ms": t_ms, "speedup": speedup}


def model_name(preset):
    return preset.get("training_model") or preset["case"]


def priority_schedule(catalog, runs, weights):
    """Use the most recent benchmark run for each preset and require every round."""
    finished = {}
    latest_time = {}
    for run in runs:
        rounds_by_case = defaultdict(dict)
        for row in run["cases"]:
            rounds_by_case[row["case"]][row["round"]] = row
        for case, rounds in rounds_by_case.items():
            finished_at = max(row.get("finished_at", run.get("updated", 0)) for row in rounds.values())
            if case in latest_time and finished_at <= latest_time[case]:
                continue
            latest_time[case] = finished_at
            expected = run.get("planned_rounds", {}).get(case, max(rounds))
            finished[case] = (
                type(expected) is int and 0 < expected <= len(rounds)
                and all(((rounds.get(number, {}).get("official")
                          or rounds.get(number, {}).get("paired") or {}).get("speedup", 0) > 1)
                        for number in range(1, expected + 1))
            )

    cases_by_model = defaultdict(list)
    for preset in catalog:
        cases_by_model[model_name(preset)].append(preset["case"])

    groups = defaultdict(list)
    for model, cases in cases_by_model.items():
        pending = [case for case in cases if not finished.get(case)]
        if pending:
            weight = weights.get(model, 0)
            groups[weight].append({"model": model, "pending_cases": pending, "total_cases": len(cases)})
    queue = [{"weight": weight, "models": groups[weight]} for weight in sorted(groups, reverse=True)]
    return {"weights": weights, "current": queue[0] if queue else None, "queue": queue}


def read_weights(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def valid_weight(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def set_weight(path: Path, model: str, weight: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        weights = read_weights(path)
        if weight == 0:
            weights.pop(model, None)
        else:
            weights[model] = weight
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(weights, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
