"""Import, export, and rebuild the portable CUDA benchmark database."""

import argparse
from collections import defaultdict
from datetime import datetime
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import tempfile
import time

from . import live
from .priorities import official_comparison, paired_comparison, priority_schedule, valid_weight


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
if not (DEFAULT_DATA / "catalog.json").is_file():
    DEFAULT_DATA = Path("data")
DEFAULT_DB = DEFAULT_DATA / "benchmark.db"
DATA_FILES = ("runs.jsonl", "catalog.json", "priorities.json", "commits.json", "baseline_progress.json")
OPTIONAL_DATA_FILES = ("opinfo_runs.jsonl",)
TABLES = ("meta", "catalog", "commits", "runs", "case_runs", "mode_metrics", "priorities")
OPINFO_TABLES = ("opinfo_runs", "opinfo_results")
SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS catalog (
    case_id TEXT PRIMARY KEY, ord INTEGER NOT NULL, group_name TEXT, workload_mode TEXT,
    ranks INTEGER, training_model TEXT, payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS commits (
    sha TEXT PRIMARY KEY, short_sha TEXT NOT NULL, committed_at REAL, subject TEXT,
    first_seen REAL, last_seen REAL, author_date REAL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, name TEXT NOT NULL, updated REAL NOT NULL, state TEXT,
    finished_cases INTEGER NOT NULL, planned_json TEXT, planned_rounds_json TEXT, current_json TEXT,
    torch_version TEXT, jittor_version TEXT, jittor_cuda TEXT,
    platform TEXT, backend TEXT, device_model TEXT, protocol TEXT, suite TEXT
);
CREATE TABLE IF NOT EXISTS case_runs (
    run_id TEXT NOT NULL, case_id TEXT NOT NULL, round INTEGER NOT NULL, gpu_exclusive INTEGER NOT NULL,
    workload_mode TEXT, ranks INTEGER, statistic TEXT, baseline TEXT, baseline_ms REAL, ratio REAL,
    parity INTEGER, compiled_parity INTEGER, jittor_selected_mode TEXT, batch_per_gpu INTEGER,
    strategy TEXT, finished_at REAL, sha TEXT, dirty INTEGER, torch_version TEXT, jittor_version TEXT,
    jittor_cuda TEXT, spec_json TEXT, official_json TEXT, ord INTEGER NOT NULL, optional_keys INTEGER NOT NULL,
    PRIMARY KEY (run_id, case_id, round),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS mode_metrics (
    run_id TEXT NOT NULL, case_id TEXT NOT NULL, round INTEGER NOT NULL, mode TEXT NOT NULL,
    status TEXT, ms REAL, execution TEXT, error TEXT, gpu TEXT, graphs INTEGER, peak_vram_gb REAL,
    compile_warmup_s REAL, setup_s REAL, comparable INTEGER, parity INTEGER, parity_details_json TEXT,
    PRIMARY KEY (run_id, case_id, round, mode),
    FOREIGN KEY (run_id, case_id, round) REFERENCES case_runs(run_id, case_id, round) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS priorities (
    model TEXT PRIMARY KEY, weight REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS opinfo_runs (
    run_id TEXT PRIMARY KEY, name TEXT NOT NULL, updated REAL NOT NULL,
    sha TEXT, dirty INTEGER, device TEXT, dtype TEXT, scale TEXT,
    execution_mode TEXT, gpu TEXT, gpu_exclusive INTEGER NOT NULL,
    torch_version TEXT, jittor_version TEXT, jittor_cuda TEXT,
    total INTEGER NOT NULL, compared_count INTEGER NOT NULL,
    skipped_count INTEGER NOT NULL, error_count INTEGER NOT NULL,
    meta_json TEXT NOT NULL, platform TEXT, protocol TEXT
);
CREATE TABLE IF NOT EXISTS opinfo_results (
    run_id TEXT NOT NULL, op_name TEXT NOT NULL, domain TEXT NOT NULL,
    shape TEXT, status TEXT NOT NULL, torch_ms REAL, jittor_ms REAL,
    jittor_first_ms REAL, speedup REAL, agree INTEGER,
    error TEXT, reason TEXT, runtime TEXT, ord INTEGER NOT NULL,
    PRIMARY KEY (run_id, op_name),
    FOREIGN KEY (run_id) REFERENCES opinfo_runs(run_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS case_runs_case_finished ON case_runs(case_id, finished_at DESC);
CREATE INDEX IF NOT EXISTS case_runs_sha_case ON case_runs(sha, case_id);
CREATE INDEX IF NOT EXISTS runs_updated ON runs(updated DESC);
CREATE INDEX IF NOT EXISTS opinfo_results_domain ON opinfo_results(run_id, domain);
CREATE INDEX IF NOT EXISTS opinfo_runs_updated ON opinfo_runs(updated DESC);
"""

SCHEMA_V2_INDEXES = """
CREATE INDEX IF NOT EXISTS runs_platform_updated ON runs(platform, updated DESC);
CREATE INDEX IF NOT EXISTS opinfo_runs_platform_updated ON opinfo_runs(platform, updated DESC);
"""


def ensure_schema(conn):
    """Create tables and idempotently migrate schema v1 databases to v2."""
    conn.executescript(SCHEMA)
    run_cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    for col in ("platform", "backend", "device_model", "protocol", "suite"):
        if col not in run_cols:
            conn.execute(f"ALTER TABLE runs ADD COLUMN {col} TEXT")
    conn.execute("UPDATE runs SET platform = 'cuda', backend = COALESCE(backend, 'cuda'), protocol = COALESCE(protocol, 'official-three-way'), suite = COALESCE(suite, 'preset') WHERE platform IS NULL OR platform = ''")
    op_cols = {row[1] for row in conn.execute("PRAGMA table_info(opinfo_runs)")}
    for col in ("platform", "protocol"):
        if col not in op_cols:
            conn.execute(f"ALTER TABLE opinfo_runs ADD COLUMN {col} TEXT")
    conn.execute("UPDATE opinfo_runs SET platform = CASE WHEN lower(COALESCE(device, '')) IN ('npu', 'acl', 'ascend') OR lower(COALESCE(gpu, '')) LIKE '%910%' OR lower(COALESCE(gpu, '')) LIKE '%ascend%' THEN 'ascend-910b3' ELSE 'cuda' END, protocol = COALESCE(protocol, 'opinfo-legacy') WHERE platform IS NULL OR platform = ''")
    conn.executescript(SCHEMA_V2_INDEXES)


CASE_FIELDS = ("gpu_exclusive", "workload_mode", "ranks", "statistic", "baseline", "baseline_ms",
               "ratio", "parity", "compiled_parity", "jittor_selected_mode", "strategy")
OPTIONAL_CASE_FIELDS = ("batch_per_gpu", "finished_at", "sha", "dirty", "torch_version",
                        "jittor_version", "jittor_cuda_version")
MODE_FIELDS = ("status", "ms", "execution", "error", "gpu", "graphs", "peak_vram_gb",
               "compile_warmup_s", "setup_s", "comparable", "parity")
BOOLEAN_FIELDS = {"gpu_exclusive", "parity", "compiled_parity", "comparable", "dirty"}
COMMIT_FIELDS = ("sha", "short_sha", "committed_at", "subject", "first_seen", "last_seen", "author_date")


def json_text(value, pretty=False):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      indent=2 if pretty else None, separators=None if pretty else (",", ":"))


def read_file(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is None:
            raise
        return default


@contextmanager
def connect(path, *, writable=False):
    if writable:
        conn = sqlite3.connect(path, timeout=30)
    else:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if writable:
            conn.execute("PRAGMA journal_mode = DELETE")
        else:
            conn.execute("BEGIN")
        yield conn
    finally:
        conn.close()


@contextmanager
def write_lock(data_dir):
    """Serialize writers that share the canonical JSON files."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / ".benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def set_meta(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json_text(value)))


def get_meta(conn, key):
    row = conn.execute("SELECT value_json FROM meta WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def store_catalog(conn, catalog):
    conn.execute("DELETE FROM catalog")
    conn.executemany("INSERT INTO catalog VALUES (?, ?, ?, ?, ?, ?, ?)", (
        (row["case"], order, row.get("group"), row.get("workload_mode"),
         row.get("ranks"), row.get("training_model"), json_text(row))
        for order, row in enumerate(catalog)
    ))


def get_catalog(conn):
    return [json.loads(row[0]) for row in conn.execute("SELECT payload_json FROM catalog ORDER BY ord")]


def load_catalog(path, data_dir):
    local = data_dir / "catalog.json"
    if local.is_file():
        return read_file(local)
    if path.is_file():
        with connect(path) as conn:
            return get_catalog(conn)
    return read_file(DEFAULT_DATA / "catalog.json")


def store_weights(conn, weights):
    if not isinstance(weights, dict) or any(not valid_weight(weight) for weight in weights.values()):
        raise ValueError("Expected model weights with nonnegative finite values")
    conn.execute("DELETE FROM priorities")
    conn.executemany("INSERT INTO priorities VALUES (?, ?)", sorted(weights.items()))


def get_weights(conn):
    return dict(conn.execute("SELECT model, weight FROM priorities ORDER BY model"))



PLATFORM_LABELS = {
    "cuda": "NVIDIA CUDA",
    "ascend-910b3": "Ascend 910B3 (ACL)",
    "ascend-910b": "Ascend 910B (ACL)",
    "ascend-npu": "Ascend NPU (ACL)",
    "rocm": "ROCm / HIP",
    "cpu": "CPU",
}


def normalize_platform_id(*, platform=None, device=None, gpu=None, backend=None):
    if platform:
        return str(platform).strip().lower()
    gpu_low = (gpu or "").lower()
    dev_low = (device or "").lower()
    back_low = (backend or "").lower()
    if dev_low == "npu" or back_low == "acl" or "ascend" in gpu_low or "910b" in gpu_low:
        if "910b3" in gpu_low:
            return "ascend-910b3"
        if "910b" in gpu_low:
            return "ascend-910b"
        return "ascend-npu"
    if dev_low == "rocm" or back_low == "rocm" or "k100" in gpu_low or "hygon" in gpu_low:
        return "rocm"
    if dev_low == "cpu" or back_low == "cpu":
        return "cpu"
    return "cuda"


def infer_run_metadata(run):
    first_gpu = run.get("device_model")
    if not first_gpu:
        for case in run.get("cases") or []:
            for metric in (case.get("modes") or {}).values():
                if metric and metric.get("gpu"):
                    first_gpu = metric["gpu"]
                    break
            if first_gpu:
                break
    platform = normalize_platform_id(
        platform=run.get("platform"),
        device=run.get("device"),
        gpu=first_gpu,
        backend=run.get("backend"),
    )
    backend = run.get("backend") or ("acl" if platform.startswith("ascend") else ("rocm" if platform == "rocm" else ("cpu" if platform == "cpu" else "cuda")))
    protocol = run.get("protocol") or ("paired-eager" if platform.startswith("ascend") else "official-three-way")
    suite = run.get("suite") or "preset"
    device_model = first_gpu or PLATFORM_LABELS.get(platform, platform)
    return platform, backend, device_model, protocol, suite


def filter_runs(runs, *, platform=None, protocol=None, suite=None):
    out = []
    for run in runs:
        r_plat, _, _, r_proto, r_suite = infer_run_metadata(run)
        if platform and r_plat != platform:
            continue
        if protocol and r_proto != protocol:
            continue
        if suite and r_suite != suite:
            continue
        out.append(run)
    return out


def filter_opinfo_runs(opinfo_runs, *, platform=None, protocol=None):
    out = []
    for run in opinfo_runs:
        r_plat = normalize_platform_id(
            platform=run.get("platform"),
            device=run.get("device"),
            gpu=run.get("gpu"),
        )
        r_proto = run.get("protocol") or (run.get("meta") or {}).get("protocol") or "opinfo-legacy"
        if platform and r_plat != platform:
            continue
        if protocol and r_proto != protocol:
            continue
        out.append(run)
    return out


def available_platforms(runs, opinfo_runs=()):
    info = {}
    for run in runs:
        plat, backend, dev_model, _, _ = infer_run_metadata(run)
        rec = info.setdefault(plat, {
            "id": plat,
            "label": PLATFORM_LABELS.get(plat, dev_model or plat),
            "backend": backend,
            "device_model": dev_model,
            "run_count": 0,
            "opinfo_count": 0,
        })
        rec["run_count"] += 1
        if dev_model and (not rec["device_model"] or rec["device_model"] == rec["label"]):
            rec["device_model"] = dev_model
    for run in opinfo_runs:
        plat = normalize_platform_id(
            platform=run.get("platform"),
            device=run.get("device"),
            gpu=run.get("gpu"),
        )
        backend = "acl" if plat.startswith("ascend") else ("cuda" if plat == "cuda" else plat)
        rec = info.setdefault(plat, {
            "id": plat,
            "label": PLATFORM_LABELS.get(plat, run.get("gpu") or plat),
            "backend": backend,
            "device_model": run.get("gpu") or PLATFORM_LABELS.get(plat, plat),
            "run_count": 0,
            "opinfo_count": 0,
        })
        rec["opinfo_count"] += 1
    order = lambda item: (0 if item["id"] == "cuda" else (1 if item["id"].startswith("ascend") else 2), item["id"])
    return sorted(info.values(), key=order)


def store_runs(conn, runs):
    case_cols = CASE_FIELDS + tuple("jittor_cuda" if name == "jittor_cuda_version" else name
                                   for name in OPTIONAL_CASE_FIELDS)
    case_cols += ("spec_json", "official_json", "ord", "optional_keys")
    case_insert = ("INSERT INTO case_runs (run_id, case_id, round, " + ", ".join(case_cols)
                   + ") VALUES (" + ", ".join("?" for _ in range(len(case_cols) + 3)) + ")")
    mode_insert = ("INSERT INTO mode_metrics (run_id, case_id, round, mode, " + ", ".join(MODE_FIELDS)
                   + ", parity_details_json) VALUES (" + ", ".join("?" for _ in range(len(MODE_FIELDS) + 5)) + ")")
    for run in sorted(runs, key=lambda item: item["id"]):
        run_id = run["id"]
        versions = run["versions"]
        # Keep newer snapshots and replace all case rows for accepted updates.
        platform, backend, device_model, protocol, suite = infer_run_metadata(run)
        existing_plat = conn.execute("SELECT platform FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if existing_plat and existing_plat[0] and existing_plat[0] != platform:
            raise ValueError(
                f"run_id {run_id!r} belongs to platform {existing_plat[0]!r}, refusing overwrite with {platform!r}"
            )
        conn.execute("""
            INSERT INTO runs (
                run_id, name, updated, state, finished_cases, planned_json, planned_rounds_json,
                current_json, torch_version, jittor_version, jittor_cuda,
                platform, backend, device_model, protocol, suite
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                name = excluded.name, updated = excluded.updated, state = excluded.state,
                finished_cases = excluded.finished_cases, planned_json = excluded.planned_json,
                planned_rounds_json = excluded.planned_rounds_json, current_json = excluded.current_json,
                torch_version = excluded.torch_version, jittor_version = excluded.jittor_version,
                jittor_cuda = excluded.jittor_cuda, platform = excluded.platform,
                backend = excluded.backend, device_model = excluded.device_model,
                protocol = excluded.protocol, suite = excluded.suite
            WHERE excluded.updated >= runs.updated
            """, (run_id, run["name"], run["updated"], run["state"], run["finished_cases"],
                  json_text(run["planned"]), json_text(run["planned_rounds"]), json_text(run["current"]),
                  versions["torch"], versions["jittor"], versions["jittor_cuda"],
                  platform, backend, device_model, protocol, suite))
        if not conn.execute("SELECT changes()").fetchone()[0]:
            continue
        conn.execute("DELETE FROM case_runs WHERE run_id = ?", (run_id,))
        for order, case in enumerate(run["cases"]):
            key = (run_id, case["case"], case["round"])
            present = sum(1 << i for i, name in enumerate(OPTIONAL_CASE_FIELDS) if name in case)
            conn.execute(case_insert, (*key, *(case.get(name) for name in CASE_FIELDS + OPTIONAL_CASE_FIELDS),
                                      json_text(case["spec"]), json_text(case["official"]), order, present))
            conn.executemany(mode_insert, (
                (*key, mode, *(metric.get(name) for name in MODE_FIELDS), json_text(metric.get("parity_details")))
                for mode, metric in sorted(case["modes"].items())
            ))


def unpack(row, name):
    value = row["jittor_cuda" if name == "jittor_cuda_version" else name]
    return bool(value) if value is not None and name in BOOLEAN_FIELDS else value


def get_runs(conn):
    modes = defaultdict(dict)
    for row in conn.execute("SELECT * FROM mode_metrics ORDER BY run_id, case_id, round, mode"):
        key = (row["run_id"], row["case_id"], row["round"])
        modes[key][row["mode"]] = {**{name: unpack(row, name) for name in MODE_FIELDS},
                                   "parity_details": json.loads(row["parity_details_json"])}
    cases = defaultdict(list)
    for row in conn.execute("SELECT * FROM case_runs ORDER BY run_id, ord"):
        key = (row["run_id"], row["case_id"], row["round"])
        optional = {name: unpack(row, name) for i, name in enumerate(OPTIONAL_CASE_FIELDS)
                    if row["optional_keys"] & (1 << i)}
        cases[row["run_id"]].append({
            "case": row["case_id"], "round": row["round"], **{name: unpack(row, name) for name in CASE_FIELDS},
            **optional, "modes": modes[key], "spec": json.loads(row["spec_json"]),
            "official": json.loads(row["official_json"]),
        })
    output = []
    for row in conn.execute("SELECT * FROM runs ORDER BY updated DESC, run_id"):
        run_dict = {
            "id": row["run_id"], "name": row["name"], "updated": row["updated"], "cases": cases[row["run_id"]],
            "state": row["state"], "current": json.loads(row["current_json"]),
            "planned_rounds": json.loads(row["planned_rounds_json"]), "planned": json.loads(row["planned_json"]),
            "finished_cases": row["finished_cases"],
            "versions": {"torch": row["torch_version"], "jittor": row["jittor_version"], "jittor_cuda": row["jittor_cuda"]},
            "platform": row["platform"] if "platform" in row.keys() and row["platform"] else None,
            "backend": row["backend"] if "backend" in row.keys() and row["backend"] else None,
            "device_model": row["device_model"] if "device_model" in row.keys() and row["device_model"] else None,
            "protocol": row["protocol"] if "protocol" in row.keys() and row["protocol"] else None,
            "suite": row["suite"] if "suite" in row.keys() and row["suite"] else None,
        }
        plat, back, dev_model, proto, suite = infer_run_metadata(run_dict)
        run_dict["platform"] = plat
        run_dict["backend"] = back
        run_dict["device_model"] = dev_model
        run_dict["protocol"] = proto
        run_dict["suite"] = suite
        if proto.startswith("paired-"):
            for c in run_dict["cases"]:
                c["paired"] = paired_comparison(c)
        output.append(run_dict)
    return output


def get_commits(conn):
    return [dict(row) for row in conn.execute("SELECT * FROM commits ORDER BY committed_at, sha")]


def git_metadata(root, sha):
    if root is None or not re.fullmatch(r"[0-9a-fA-F]{7,64}", sha):
        return {}
    try:
        result = subprocess.check_output(
            ["git", "-C", str(root), "show", "-s", "--format=%ct%x1f%s%x1f%at", sha, "--"],
            text=True, encoding="utf-8", errors="replace", stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
        committed, subject, author = result.rstrip("\n").split("\x1f", 2)
        return {"committed_at": float(committed), "subject": subject, "author_date": float(author)}
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {}


def commit_records(spans, known, jittor_root=None):
    """Return commit records with Git timestamps when the object is available."""
    records = {row["sha"]: {key: row.get(key) for key in COMMIT_FIELDS} for row in known}
    for sha, first, last in spans:
        row = records.setdefault(sha, dict.fromkeys(COMMIT_FIELDS))
        row.update(sha=sha, short_sha=row["short_sha"] or sha[:9], first_seen=first, last_seen=last)
        if row["author_date"] is None and row["subject"] is None:
            row["committed_at"] = first
            row.update(git_metadata(jittor_root, sha))
    return sorted(records.values(), key=lambda row: (row["committed_at"] or 0, row["sha"]))


def observed_spans(runs):
    spans = {}
    for run in runs:
        for case in run["cases"]:
            sha = case.get("sha")
            if not sha:
                continue
            when = case.get("finished_at")
            when = run["updated"] if when is None else when
            first, last = spans.get(sha, (when, when))
            spans[sha] = (min(first, when), max(last, when))
    return [(sha, *span) for sha, span in spans.items()]


def _has_table(conn, name):
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone())


def summarize_opinfo_results(results):
    compared = [row for row in results if row["status"] == "ok"]
    speedups = [row["speedup"] for row in compared if row.get("speedup") and row["speedup"] > 0]
    faster = sum(1 for val in speedups if val > 1.0)
    slower = len(speedups) - faster
    mismatches = sum(1 for row in compared if row.get("agree") is False)
    skipped = sum(1 for row in results if row["status"] == "skipped")
    errors = sum(1 for row in results if row["status"] == "error")
    geomean = math.exp(sum(math.log(val) for val in speedups) / len(speedups)) if speedups else None
    med = statistics.median(speedups) if speedups else None

    by_domain = defaultdict(list)
    for row in results:
        by_domain[row["domain"]].append(row)
    domains = []
    for domain in sorted(by_domain):
        items = by_domain[domain]
        dom_ok = [item for item in items if item["status"] == "ok"]
        dom_sp = [item["speedup"] for item in dom_ok if item.get("speedup") and item["speedup"] > 0]
        dom_faster = sum(1 for val in dom_sp if val > 1.0)
        dom_slower = len(dom_sp) - dom_faster
        dom_geo = math.exp(sum(math.log(val) for val in dom_sp) / len(dom_sp)) if dom_sp else None
        dom_med = statistics.median(dom_sp) if dom_sp else None
        worst = min(dom_ok, key=lambda item: item["speedup"] if item.get("speedup") else float("inf"), default=None)
        domains.append({
            "domain": domain,
            "total": len(items),
            "compared": len(dom_ok),
            "faster": dom_faster,
            "slower": dom_slower,
            "mismatches": sum(1 for item in dom_ok if item.get("agree") is False),
            "skipped": sum(1 for item in items if item["status"] == "skipped"),
            "errors": sum(1 for item in items if item["status"] == "error"),
            "geomean_speedup": dom_geo,
            "median_speedup": dom_med,
            "slowest_op": worst["name"] if worst else None,
            "slowest_speedup": worst["speedup"] if worst else None,
        })

    return {
        "total": len(results),
        "compared": len(compared),
        "faster": faster,
        "slower": slower,
        "mismatches": mismatches,
        "skipped": skipped,
        "errors": errors,
        "geomean_speedup": geomean,
        "median_speedup": med,
        "domains": domains,
    }


def normalize_opinfo_document(document, *, run_id=None, name=None):
    """Normalize either a raw bench_opinfo.py JSON report or a stored opinfo_run dict."""
    if "results" in document and "id" in document:
        return document
    meta = dict(document.get("meta") or {})
    device = meta.get("device") or "cuda"
    dtype = meta.get("dtype") or "float32"
    scale = meta.get("scale") or "medium"
    updated = meta.get("finished_at")
    if updated is None:
        updated = time.time()
    resolved_id = run_id or meta.get("run_id") or f"opinfo-{device}-{dtype}-{scale}-{int(updated)}"
    resolved_name = name or meta.get("name") or f"OpInfo ({device} · {dtype} · {scale})"
    exclusivity = meta.get("gpu_exclusivity")
    gpu_exclusive = bool(isinstance(exclusivity, dict) and (exclusivity.get("verified") is True or _evidence_is_valid(exclusivity)))
    if isinstance(exclusivity, dict) and isinstance(exclusivity.get("npus"), list) and exclusivity["npus"]:
        npu_name = exclusivity["npus"][0].get("name")
        if npu_name and (not meta.get("gpu") or meta.get("gpu") == "Ascend NPU"):
            meta["gpu"] = npu_name

    results = []
    seen = set()
    for row in document.get("compared") or []:
        t_ms = row.get("torch_ms")
        j_ms = row.get("jittor_ms")
        speedup = row.get("speedup")
        if speedup is None and t_ms and j_ms and t_ms > 0 and j_ms > 0:
            speedup = t_ms / j_ms
        elif speedup is None and row.get("ratio") and row["ratio"] > 0:
            speedup = 1.0 / row["ratio"]
        entry = {
            "name": row["name"],
            "domain": row.get("domain") or "unknown",
            "shape": row.get("shape") or "",
            "status": "ok",
            "torch_ms": t_ms,
            "jittor_ms": j_ms,
            "jittor_first_ms": row.get("jittor_first_ms"),
            "speedup": speedup,
            "agree": None if row.get("agree") is None else bool(row.get("agree")),
            "error": None,
            "reason": None,
            "runtime": None,
        }
        results.append(entry)
        seen.add(entry["name"])
    for row in document.get("skipped") or []:
        if row["name"] in seen:
            continue
        results.append({
            "name": row["name"],
            "domain": row.get("domain") or "unknown",
            "shape": "",
            "status": "skipped",
            "torch_ms": None,
            "jittor_ms": None,
            "jittor_first_ms": None,
            "speedup": None,
            "agree": None,
            "error": None,
            "reason": row.get("reason"),
            "runtime": None,
        })
        seen.add(row["name"])
    for row in document.get("errors") or []:
        if row["name"] in seen:
            continue
        results.append({
            "name": row["name"],
            "domain": row.get("domain") or "unknown",
            "shape": "",
            "status": "error",
            "torch_ms": None,
            "jittor_ms": None,
            "jittor_first_ms": None,
            "speedup": None,
            "agree": None,
            "error": row.get("error"),
            "reason": None,
            "runtime": row.get("runtime"),
        })
        seen.add(row["name"])

    return {
        "id": resolved_id,
        "name": resolved_name,
        "updated": float(updated),
        "sha": meta.get("sha"),
        "dirty": meta.get("dirty"),
        "device": device,
        "dtype": dtype,
        "scale": scale,
        "execution_mode": meta.get("execution_mode") or "eager",
        "gpu": meta.get("gpu"),
        "gpu_exclusive": gpu_exclusive,
        "versions": {
            "torch": meta.get("torch_version"),
            "jittor": meta.get("jittor_version"),
            "jittor_cuda": meta.get("jittor_cuda"),
        },
        "total": int(meta.get("total") or len(results)),
        "compared_count": sum(1 for row in results if row["status"] == "ok"),
        "skipped_count": sum(1 for row in results if row["status"] == "skipped"),
        "error_count": sum(1 for row in results if row["status"] == "error"),
        "meta": meta,
        "results": results,
    }


def store_opinfo_runs(conn, opinfo_runs):
    for raw in sorted(opinfo_runs, key=lambda item: item["id"]):
        run = normalize_opinfo_document(raw)
        versions = run.get("versions") or {}
        op_platform = normalize_platform_id(
            platform=run.get("platform"),
            device=run.get("device"),
            gpu=run.get("gpu"),
        )
        op_protocol = run.get("protocol") or (run.get("meta") or {}).get("protocol") or "opinfo-legacy"
        existing_op_plat = conn.execute("SELECT platform FROM opinfo_runs WHERE run_id = ?", (run["id"],)).fetchone()
        if existing_op_plat and existing_op_plat[0] and existing_op_plat[0] != op_platform:
            raise ValueError(
                f"opinfo run_id {run['id']!r} belongs to platform {existing_op_plat[0]!r}, refusing overwrite with {op_platform!r}"
            )
        conn.execute("""
            INSERT INTO opinfo_runs (
                run_id, name, updated, sha, dirty, device, dtype, scale,
                execution_mode, gpu, gpu_exclusive, torch_version, jittor_version, jittor_cuda,
                total, compared_count, skipped_count, error_count, meta_json, platform, protocol
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                name = excluded.name, updated = excluded.updated, sha = excluded.sha,
                dirty = excluded.dirty, device = excluded.device, dtype = excluded.dtype,
                scale = excluded.scale, execution_mode = excluded.execution_mode,
                gpu = excluded.gpu, gpu_exclusive = excluded.gpu_exclusive,
                torch_version = excluded.torch_version, jittor_version = excluded.jittor_version,
                jittor_cuda = excluded.jittor_cuda, total = excluded.total,
                compared_count = excluded.compared_count, skipped_count = excluded.skipped_count,
                error_count = excluded.error_count, meta_json = excluded.meta_json,
                platform = excluded.platform, protocol = excluded.protocol
            WHERE excluded.updated >= opinfo_runs.updated
            """, (
            run["id"], run["name"], run["updated"], run.get("sha"),
            None if run.get("dirty") is None else int(bool(run["dirty"])),
            run.get("device"), run.get("dtype"), run.get("scale"),
            run.get("execution_mode") or "eager", run.get("gpu"), int(bool(run.get("gpu_exclusive"))),
            versions.get("torch"), versions.get("jittor"), versions.get("jittor_cuda"),
            run["total"], run["compared_count"], run["skipped_count"], run["error_count"],
            json_text(run.get("meta") or {}), op_platform, op_protocol,
        ))
        if not conn.execute("SELECT changes()").fetchone()[0]:
            continue
        conn.execute("DELETE FROM opinfo_results WHERE run_id = ?", (run["id"],))
        conn.executemany(
            "INSERT INTO opinfo_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ((
                run["id"], item["name"], item["domain"], item.get("shape") or "",
                item["status"], item.get("torch_ms"), item.get("jittor_ms"),
                item.get("jittor_first_ms"), item.get("speedup"),
                None if item.get("agree") is None else int(bool(item["agree"])),
                item.get("error"), item.get("reason"), item.get("runtime"), order,
            ) for order, item in enumerate(run["results"])),
        )


def get_opinfo_runs(conn, *, include_summary=True):
    if not _has_table(conn, "opinfo_runs"):
        return []
    by_run = defaultdict(list)
    for row in conn.execute("SELECT * FROM opinfo_results ORDER BY run_id, ord"):
        by_run[row["run_id"]].append({
            "name": row["op_name"],
            "domain": row["domain"],
            "shape": row["shape"],
            "status": row["status"],
            "torch_ms": row["torch_ms"],
            "jittor_ms": row["jittor_ms"],
            "jittor_first_ms": row["jittor_first_ms"],
            "speedup": row["speedup"],
            "agree": None if row["agree"] is None else bool(row["agree"]),
            "error": row["error"],
            "reason": row["reason"],
            "runtime": row["runtime"],
        })
    output = []
    for row in conn.execute("SELECT * FROM opinfo_runs ORDER BY updated DESC, run_id"):
        results = by_run[row["run_id"]]
        entry = {
            "id": row["run_id"],
            "name": row["name"],
            "updated": row["updated"],
            "sha": row["sha"],
            "dirty": None if row["dirty"] is None else bool(row["dirty"]),
            "device": row["device"],
            "platform": (row["platform"] if "platform" in row.keys() and row["platform"]
                         else normalize_platform_id(device=row["device"], gpu=row["gpu"])),
            "protocol": (row["protocol"] if "protocol" in row.keys() and row["protocol"]
                         else (json.loads(row["meta_json"]).get("protocol") or "opinfo-legacy")),
            "dtype": row["dtype"],
            "scale": row["scale"],
            "execution_mode": row["execution_mode"],
            "gpu": row["gpu"],
            "gpu_exclusive": bool(row["gpu_exclusive"]),
            "versions": {
                "torch": row["torch_version"],
                "jittor": row["jittor_version"],
                "jittor_cuda": row["jittor_cuda"],
            },
            "total": row["total"],
            "compared_count": row["compared_count"],
            "skipped_count": row["skipped_count"],
            "error_count": row["error_count"],
            "meta": json.loads(row["meta_json"]),
            "results": results,
        }
        if include_summary:
            entry["summary"] = summarize_opinfo_results(results)
        output.append(entry)
    return output


def refresh_metadata(conn, baseline, known_commits, jittor_root):
    spans = list(conn.execute("""
        SELECT sha, min(coalesce(finished_at, updated)), max(coalesce(finished_at, updated))
        FROM case_runs JOIN runs USING (run_id)
        WHERE sha IS NOT NULL AND sha <> '' GROUP BY sha
        """))
    if _has_table(conn, "opinfo_runs"):
        op_spans = list(conn.execute("""
            SELECT sha, min(updated), max(updated)
            FROM opinfo_runs
            WHERE sha IS NOT NULL AND sha <> '' GROUP BY sha
            """))
        merged = {}
        for sha, first, last in spans + op_spans:
            prev = merged.get(sha)
            merged[sha] = (first, last) if prev is None else (min(prev[0], first), max(prev[1], last))
        spans = [(sha, first, last) for sha, (first, last) in merged.items()]
    commits = commit_records(spans, known_commits, jittor_root)
    conn.executemany("INSERT OR REPLACE INTO commits VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (tuple(row[key] for key in COMMIT_FIELDS) for row in commits))
    set_meta(conn, "schema_version", SCHEMA_VERSION)
    set_meta(conn, "baseline_progress", baseline)
    set_meta(conn, "updated_at", conn.execute("SELECT max(updated) FROM runs").fetchone()[0])


def snapshot(conn):
    catalog, runs = get_catalog(conn), get_runs(conn)
    return {"catalog": catalog, "runs": runs, "baseline_progress": get_meta(conn, "baseline_progress"),
            "priorities": priority_schedule(catalog, runs, get_weights(conn))}


def write_file(path, content):
    payload = content.encode("utf-8")
    if path.is_file() and path.read_bytes() == payload:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _export(conn, data_dir):
    runs = sorted(get_runs(conn), key=lambda row: row["id"])
    write_file(data_dir / "runs.jsonl", "".join(json_text(run) + "\n" for run in runs))
    opinfo_runs = sorted(get_opinfo_runs(conn, include_summary=False), key=lambda row: row["id"])
    opinfo_path = data_dir / "opinfo_runs.jsonl"
    if opinfo_runs:
        write_file(opinfo_path, "".join(json_text(run) + "\n" for run in opinfo_runs))
    else:
        opinfo_path.unlink(missing_ok=True)
    for name, value in (("catalog.json", get_catalog(conn)), ("priorities.json", get_weights(conn)),
                        ("commits.json", get_commits(conn)), ("baseline_progress.json", get_meta(conn, "baseline_progress"))):
        path = data_dir / name
        if value is None:
            path.unlink(missing_ok=True)
        else:
            write_file(path, json_text(value, pretty=True) + "\n")


def export(path, data_dir):
    with write_lock(data_dir), connect(path) as conn:
        _export(conn, data_dir)


def ingest_runs(path, data_dir, runs, *, catalog=None, baseline=None, weights=None, jittor_root=None):
    """Upsert completed or live snapshots and synchronize the Git records."""
    with write_lock(data_dir):
        if catalog is None:
            catalog = load_catalog(path, data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path, writable=True) as conn:
            ensure_schema(conn)
            with conn:
                store_catalog(conn, catalog)
                store_runs(conn, runs)
                if weights is not None:
                    store_weights(conn, weights)
                elif not conn.execute("SELECT 1 FROM meta WHERE key = 'schema_version'").fetchone():
                    store_weights(conn, read_file(data_dir / "priorities.json", {}))
                if baseline is None:
                    baseline = get_meta(conn, "baseline_progress")
                refresh_metadata(conn, baseline, get_commits(conn), jittor_root)
            conn.execute("VACUUM")
            _export(conn, data_dir)
    return len(runs)


def ingest_opinfo_runs(path, data_dir, opinfo_runs, *, jittor_root=None):
    """Upsert OpInfo operator sweep reports and synchronize canonical JSONL."""
    normalized = [normalize_opinfo_document(item) for item in opinfo_runs]
    with write_lock(data_dir):
        catalog = load_catalog(path, data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path, writable=True) as conn:
            ensure_schema(conn)
            with conn:
                if not conn.execute("SELECT 1 FROM catalog LIMIT 1").fetchone():
                    store_catalog(conn, catalog)
                if not conn.execute("SELECT 1 FROM meta WHERE key = 'schema_version'").fetchone():
                    store_weights(conn, read_file(data_dir / "priorities.json", {}))
                store_opinfo_runs(conn, normalized)
                baseline = get_meta(conn, "baseline_progress")
                refresh_metadata(conn, baseline, get_commits(conn), jittor_root)
            conn.execute("VACUUM")
            _export(conn, data_dir)
    return len(normalized)


def ingest_opinfo_file(path, data_dir, file_path, *, run_id=None, name=None, jittor_root=None):
    document = read_file(Path(file_path))
    record = normalize_opinfo_document(document, run_id=run_id, name=name)
    return ingest_opinfo_runs(path, data_dir, [record], jittor_root=jittor_root)


def ingest(path, data_dir, labs, *, weights_file=None, jittor_root=None):
    catalog = load_catalog(path, data_dir)
    known_ids = []
    if path.is_file():
        with connect(path) as conn:
            known_ids = [row[0] for row in conn.execute("SELECT run_id FROM runs")]
    incoming = live.snapshot(live.state_directories(labs), catalog, known_ids)
    weights = read_file(weights_file) if weights_file is not None else None
    return ingest_runs(path, data_dir, incoming["runs"], catalog=catalog,
                       baseline=incoming["baseline_progress"], weights=weights, jittor_root=jittor_root)



def _parse_timestamp(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return time.time()


def _extract_median_ms(rec):
    if not rec or rec.get("status") != "ok":
        return None
    if isinstance(rec.get("median_ms"), (int, float)) and math.isfinite(rec["median_ms"]) and rec["median_ms"] > 0:
        return float(rec["median_ms"])
    if isinstance(rec.get("median_s"), (int, float)) and math.isfinite(rec["median_s"]) and rec["median_s"] > 0:
        return float(rec["median_s"]) * 1000.0
    return None


def _extract_first_s(rec):
    if not rec:
        return None
    if isinstance(rec.get("first_step_s"), (int, float)) and math.isfinite(rec["first_step_s"]):
        return float(rec["first_step_s"])
    if isinstance(rec.get("first_ms"), (int, float)) and math.isfinite(rec["first_ms"]):
        return float(rec["first_ms"]) / 1000.0
    return None


def _extract_peak_gb(rec):
    if not rec:
        return None
    val = rec.get("peak_device_bytes")
    if val is None:
        val = rec.get("peak_memory_bytes")
    if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
        return float(val) / (1024 ** 3)
    return None


def _extract_version(rec, runtime):
    if not rec:
        return None
    versions = rec.get("versions") if isinstance(rec.get("versions"), dict) else {}
    if runtime == "torch":
        return rec.get("torch_version") or versions.get("torch_npu") or versions.get("torch")
    return rec.get("jittor_version") or versions.get("jittor")


def _evidence_is_valid(evidence):
    if not isinstance(evidence, dict):
        return False
    if evidence.get("exclusive") is not True:
        return False
    if evidence.get("returncode") != 0:
        return False
    if evidence.get("interrupted"):
        return False
    if evidence.get("foreign_processes"):
        return False
    samples = evidence.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        return False
    return True


def _compute_compat_parity(tr, jr):
    """Compare real torch_compat outputs using the same RMS disagreement logic as report.py."""
    if not tr or not jr or tr.get("status") != "ok" or jr.get("status") != "ok":
        return False, {"reason": "non-ok status"}
    # Require explicit fallback count on Jittor
    if "fallbacks" in jr:
        fallbacks = jr["fallbacks"]
    elif "cpu_fallbacks" in jr:
        fallbacks = jr["cpu_fallbacks"]
    else:
        fallbacks = None
    details = {"cpu_fallbacks": fallbacks}
    if type(fallbacks) is not int or fallbacks != 0:
        return (None if fallbacks is None else False), details

    # Check device placement if recorded
    for rec in (tr, jr):
        obs = rec.get("observed_device")
        dev = rec.get("device")
        if obs is not None and dev is not None and obs != dev:
            details["reason"] = f"observed_device mismatch ({obs} != {dev})"
            return False, details

    if tr.get("stochastic") or jr.get("stochastic"):
        details["stochastic"] = True
        return None, details

    # Prefer full per-step `values` list (real torch_compat runner format)
    t_vals = tr.get("values")
    j_vals = jr.get("values")
    if isinstance(t_vals, list) and isinstance(j_vals, list):
        pairs = [(x, y) for x, y in zip(j_vals, t_vals)
                 if isinstance(x, (int, float)) and isinstance(y, (int, float))]
        if (tr.get("mode") or jr.get("mode")) == "train":
            pairs = pairs[:2]
        if not pairs:
            details["reason"] = "missing numeric values"
            return None, details
        if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in pairs):
            details["reason"] = "non-finite value"
            return False, details
        scale = max((sum(y * y for _, y in pairs) / len(pairs)) ** 0.5, 1e-12)
        dis = max(abs(x - y) for x, y in pairs) / scale
        details["disagreement"] = dis
        details["num_values"] = len(pairs)
        return (dis <= 5e-2), details

    # Fallback: scalar `value` field (used by compact unit-test fixtures)
    tv = tr.get("value")
    jv = jr.get("value")
    details["torch_val"] = tv
    details["jittor_val"] = jv
    if tv is None or jv is None:
        details["reason"] = "missing numeric value"
        return None, details
    if not (isinstance(tv, (int, float)) and isinstance(jv, (int, float))
            and math.isfinite(tv) and math.isfinite(jv)):
        return False, details
    rel = abs(tv - jv) / max(1.0, abs(tv))
    details["rel_diff"] = rel
    return (rel <= 5e-2), details


def _normalize_torch_compat_run(document, *, evidence=None, run_id=None, name=None,
                                platform=None, protocol="paired-eager", suite="preset", catalog=None):
    """Convert benchmarks/torch_compat/run.py results.json into a dashboard run dict."""
    meta = document.get("meta") or {}
    rows = document.get("results") or []
    by_workload = defaultdict(dict)
    for rec in rows:
        wl = rec.get("workload")
        rt = rec.get("runtime")
        if wl and rt:
            by_workload[wl][rt] = rec

    cat_by_case = {item["case"]: item for item in (catalog or [])}
    gpu_name = meta.get("gpu") or ""
    if evidence and isinstance(evidence.get("npus"), list) and evidence["npus"]:
        gpu_name = evidence["npus"][0].get("name") or gpu_name
    device = meta.get("device") or ("npu" if (evidence and evidence.get("device_type") == "npu") else "cuda")
    resolved_platform = normalize_platform_id(platform=platform, device=device, gpu=gpu_name)
    backend = "acl" if resolved_platform.startswith("ascend") else ("cuda" if resolved_platform == "cuda" else resolved_platform)
    exclusive = _evidence_is_valid(evidence)
    finished = _parse_timestamp(meta.get("finished_at") or meta.get("finished"))
    sha = meta.get("commit") or (evidence or {}).get("jittor_sha")
    dirty = bool(meta.get("dirty")) if meta.get("dirty") is not None else False
    torch_ver = None
    jittor_ver = None
    for pair in by_workload.values():
        if not torch_ver and pair.get("torch"):
            torch_ver = _extract_version(pair["torch"], "torch")
        if not jittor_ver and pair.get("jittor"):
            jittor_ver = _extract_version(pair["jittor"], "jittor")

    resolved_id = run_id or f"{resolved_platform}-{protocol}-{int(finished)}"
    resolved_name = name or f"{PLATFORM_LABELS.get(resolved_platform, resolved_platform)} ({protocol})"

    cases = []
    for wl, pair in by_workload.items():
        tr = pair.get("torch")
        jr = pair.get("jittor")
        cat = cat_by_case.get(wl, {})
        modes = {}
        if tr:
            t_ms = _extract_median_ms(tr)
            t_ok = tr.get("status") == "ok" and t_ms is not None
            modes["eager"] = {
                "status": tr.get("status") or "failed",
                "ms": t_ms,
                "execution": tr.get("compile_mode") or tr.get("compile") or "eager",
                "error": tr.get("error"),
                "gpu": gpu_name or None,
                "graphs": None,
                "peak_vram_gb": _extract_peak_gb(tr),
                "compile_warmup_s": _extract_first_s(tr),
                "setup_s": tr.get("setup_s"),
                "comparable": t_ok,
                "parity": t_ok,
                "parity_details": None,
            }
        if jr:
            j_ms = _extract_median_ms(jr)
            j_ok = jr.get("status") == "ok" and j_ms is not None
            parity_ok, parity_details = _compute_compat_parity(tr, jr)
            fallbacks = parity_details.get("cpu_fallbacks")
            comparable = j_ok and (fallbacks == 0) and (parity_ok is not None)
            modes["jittor"] = {
                "status": jr.get("status") or "failed",
                "ms": j_ms,
                "execution": "acl-graph" if "graph" in protocol else "eager",
                "error": jr.get("error"),
                "gpu": gpu_name or None,
                "graphs": None,
                "peak_vram_gb": _extract_peak_gb(jr),
                "compile_warmup_s": _extract_first_s(jr),
                "setup_s": jr.get("setup_s"),
                "comparable": comparable,
                "parity": parity_ok,
                "parity_details": parity_details,
            }
        t_ms = modes.get("eager", {}).get("ms")
        j_ms = modes.get("jittor", {}).get("ms")
        ratio = (j_ms / t_ms) if (t_ms and j_ms and t_ms > 0) else None
        row = {
            "case": wl,
            "round": 1,
            "gpu_exclusive": exclusive,
            "workload_mode": cat.get("workload_mode") or (jr or tr or {}).get("mode") or ("train" if "train" in wl else "infer"),
            "ranks": cat.get("ranks") or 1,
            "statistic": "median",
            "baseline": "eager" if t_ms else None,
            "baseline_ms": t_ms,
            "ratio": ratio,
            "parity": modes.get("jittor", {}).get("parity"),
            "compiled_parity": None,
            "jittor_selected_mode": "jittor_compiled" if "graph" in protocol else "jittor_eager",
            "strategy": None,
            "finished_at": float(finished),
            "sha": sha,
            "dirty": dirty,
            "torch_version": torch_ver,
            "jittor_version": jittor_ver,
            "modes": modes,
            "spec": cat.get("spec") or {"dtype": (jr or tr or {}).get("dtype")},
            "official": None,
        }
        row["official"] = official_comparison(row)
        row["paired"] = paired_comparison(row)
        cases.append(row)

    return {
        "id": resolved_id,
        "name": resolved_name,
        "updated": float(finished),
        "state": "finished",
        "finished_cases": len(cases),
        "planned": [c["case"] for c in cases],
        "planned_rounds": {c["case"]: 1 for c in cases},
        "current": None,
        "versions": {
            "torch": torch_ver,
            "jittor": jittor_ver,
            "jittor_cuda": (evidence or {}).get("cann_version"),
        },
        "platform": resolved_platform,
        "backend": backend,
        "device_model": gpu_name or PLATFORM_LABELS.get(resolved_platform, resolved_platform),
        "protocol": protocol,
        "suite": suite,
        "cases": cases,
    }


def ingest_torch_compat_file(path, data_dir, results_file, *, evidence_file=None,
                             run_id=None, name=None, platform=None, protocol="paired-eager",
                             suite="preset", jittor_root=None):
    document = read_file(results_file)
    evidence = read_file(evidence_file) if evidence_file and Path(evidence_file).is_file() else None
    catalog = load_catalog(path, data_dir)
    run = _normalize_torch_compat_run(
        document, evidence=evidence, run_id=run_id, name=name,
        platform=platform, protocol=protocol, suite=suite, catalog=catalog,
    )
    return ingest_runs(path, data_dir, [run], catalog=catalog, jittor_root=jittor_root)


def rebuild(path, data_dir):
    with write_lock(data_dir):
        catalog = read_file(data_dir / "catalog.json")
        weights = read_file(data_dir / "priorities.json", {})
        commits = read_file(data_dir / "commits.json", [])
        baseline = read_file(data_dir / "baseline_progress.json") if (data_dir / "baseline_progress.json").is_file() else None
        with (data_dir / "runs.jsonl").open(encoding="utf-8") as source:
            runs = [json.loads(line) for line in source if line.strip()]
        opinfo_path = data_dir / "opinfo_runs.jsonl"
        opinfo_runs = []
        if opinfo_path.is_file():
            with opinfo_path.open(encoding="utf-8") as source:
                opinfo_runs = [json.loads(line) for line in source if line.strip()]
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with connect(temporary, writable=True) as conn:
                ensure_schema(conn)
                with conn:
                    store_catalog(conn, catalog)
                    store_weights(conn, weights)
                    store_runs(conn, live.merge_runs([], runs))
                    if opinfo_runs:
                        store_opinfo_runs(conn, opinfo_runs)
                    refresh_metadata(conn, baseline, commits, None)
                conn.execute("VACUUM")
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return len(runs)


def update_weight(path, data_dir, model, weight):
    if not valid_weight(weight):
        raise ValueError("Expected a nonnegative finite weight")
    with write_lock(data_dir), connect(path, writable=True) as conn:
        with conn:
            if weight == 0:
                conn.execute("DELETE FROM priorities WHERE model = ?", (model,))
            else:
                conn.execute("INSERT OR REPLACE INTO priorities VALUES (?, ?)", (model, weight))
        write_file(data_dir / "priorities.json", json_text(get_weights(conn), pretty=True) + "\n")


def counts(conn):
    return {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in TABLES}


def opinfo_counts(conn):
    if not _has_table(conn, "opinfo_runs"):
        return {table: 0 for table in OPINFO_TABLES}
    return {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in OPINFO_TABLES}


def main():
    from . import history

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "ingest-opinfo", "ingest-torch-compat", "rebuild", "export", "summary", "commits", "compare"):
        action = subparsers.add_parser(name)
        action.add_argument("--db", type=Path, help="database path (defaults to benchmark.db in --data-dir)")
        action.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        if name == "ingest":
            action.add_argument("--lab", type=Path, action="append", required=True)
            action.add_argument("--weights-file", type=Path)
            action.add_argument("--jittor-root", type=Path, default=os.environ.get("JITTOR_ROOT"))
        if name == "ingest-opinfo":
            action.add_argument("--file", type=Path, required=True, help="opinfo_results.json path")
            action.add_argument("--run-id", help="override OpInfo run ID")
            action.add_argument("--name", help="override display name")
            action.add_argument("--jittor-root", type=Path, default=os.environ.get("JITTOR_ROOT"))
        if name == "ingest-torch-compat":
            action.add_argument("--file", type=Path, required=True, help="torch_compat results.json path")
            action.add_argument("--evidence", type=Path, help="optional npu/gpu evidence JSON path")
            action.add_argument("--run-id", help="override run ID")
            action.add_argument("--name", help="override display name")
            action.add_argument("--platform", help="platform ID (e.g. ascend-910b3)")
            action.add_argument("--protocol", default="paired-eager", help="measurement protocol")
            action.add_argument("--suite", default="preset", help="workload suite")
            action.add_argument("--jittor-root", type=Path, default=os.environ.get("JITTOR_ROOT"))
        if name == "compare":
            action.add_argument("--base", required=True)
            action.add_argument("--head", required=True)
    args = parser.parse_args()
    path = args.db or args.data_dir / "benchmark.db"
    try:
        if args.command == "ingest":
            count = ingest(path, args.data_dir, args.lab, weights_file=args.weights_file, jittor_root=args.jittor_root)
            print(f"Ingested {count} runs into {path}")
        elif args.command == "ingest-opinfo":
            count = ingest_opinfo_file(
                path, args.data_dir, args.file,
                run_id=args.run_id, name=args.name, jittor_root=args.jittor_root,
            )
            print(f"Ingested {count} OpInfo sweep(s) into {path}")
        elif args.command == "ingest-torch-compat":
            count = ingest_torch_compat_file(
                path, args.data_dir, args.file, evidence_file=args.evidence,
                run_id=args.run_id, name=args.name, platform=args.platform,
                protocol=args.protocol, suite=args.suite, jittor_root=args.jittor_root,
            )
            print(f"Ingested {count} torch-compat run(s) into {path}")
        elif args.command == "rebuild":
            count = rebuild(path, args.data_dir)
            print(f"Rebuilt {path} from {count} runs")
        elif args.command == "export":
            export(path, args.data_dir)
            print(f"Exported {path} to {args.data_dir}")
        else:
            with connect(path) as conn:
                runs = get_runs(conn)
                if args.command == "summary":
                    result = {"tables": counts(conn), "opinfo_tables": opinfo_counts(conn),
                              "database_bytes": path.stat().st_size,
                              "latest": history.summary(history.latest_rows(runs).values())}
                else:
                    index = history.CommitHistory(get_catalog(conn), runs, get_commits(conn))
                    result = index.timeline() if args.command == "commits" else index.compare(args.base, args.head)
            print(json_text(result, pretty=True))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
