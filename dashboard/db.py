"""Import, export, and rebuild the portable CUDA benchmark database."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile

from . import live
from .priorities import priority_schedule, valid_weight


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
if not (DEFAULT_DATA / "catalog.json").is_file():
    DEFAULT_DATA = Path("data")
DEFAULT_DB = DEFAULT_DATA / "benchmark.db"
DATA_FILES = ("runs.jsonl", "catalog.json", "priorities.json", "commits.json", "baseline_progress.json")
TABLES = ("meta", "catalog", "commits", "runs", "case_runs", "mode_metrics", "priorities")
SCHEMA_VERSION = 1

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
    torch_version TEXT, jittor_version TEXT, jittor_cuda TEXT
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
CREATE INDEX IF NOT EXISTS case_runs_case_finished ON case_runs(case_id, finished_at DESC);
CREATE INDEX IF NOT EXISTS case_runs_sha_case ON case_runs(sha, case_id);
CREATE INDEX IF NOT EXISTS runs_updated ON runs(updated DESC);
"""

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
        conn.execute("""
            INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                name = excluded.name, updated = excluded.updated, state = excluded.state,
                finished_cases = excluded.finished_cases, planned_json = excluded.planned_json,
                planned_rounds_json = excluded.planned_rounds_json, current_json = excluded.current_json,
                torch_version = excluded.torch_version, jittor_version = excluded.jittor_version,
                jittor_cuda = excluded.jittor_cuda
            WHERE excluded.updated >= runs.updated
            """, (run_id, run["name"], run["updated"], run["state"], run["finished_cases"],
                  json_text(run["planned"]), json_text(run["planned_rounds"]), json_text(run["current"]),
                  versions["torch"], versions["jittor"], versions["jittor_cuda"]))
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
    return [{
        "id": row["run_id"], "name": row["name"], "updated": row["updated"], "cases": cases[row["run_id"]],
        "state": row["state"], "current": json.loads(row["current_json"]),
        "planned_rounds": json.loads(row["planned_rounds_json"]), "planned": json.loads(row["planned_json"]),
        "finished_cases": row["finished_cases"],
        "versions": {"torch": row["torch_version"], "jittor": row["jittor_version"], "jittor_cuda": row["jittor_cuda"]},
    } for row in conn.execute("SELECT * FROM runs ORDER BY updated DESC, run_id")]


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


def refresh_metadata(conn, baseline, known_commits, jittor_root):
    spans = conn.execute("""
        SELECT sha, min(coalesce(finished_at, updated)), max(coalesce(finished_at, updated))
        FROM case_runs JOIN runs USING (run_id)
        WHERE sha IS NOT NULL AND sha <> '' GROUP BY sha
        """)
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
            conn.executescript(SCHEMA)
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


def rebuild(path, data_dir):
    with write_lock(data_dir):
        catalog = read_file(data_dir / "catalog.json")
        weights = read_file(data_dir / "priorities.json", {})
        commits = read_file(data_dir / "commits.json", [])
        baseline = read_file(data_dir / "baseline_progress.json") if (data_dir / "baseline_progress.json").is_file() else None
        with (data_dir / "runs.jsonl").open(encoding="utf-8") as source:
            runs = [json.loads(line) for line in source if line.strip()]
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with connect(temporary, writable=True) as conn:
                conn.executescript(SCHEMA)
                with conn:
                    store_catalog(conn, catalog)
                    store_weights(conn, weights)
                    store_runs(conn, live.merge_runs([], runs))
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


def main():
    from . import history

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "rebuild", "export", "summary", "commits", "compare"):
        action = subparsers.add_parser(name)
        action.add_argument("--db", type=Path, help="database path (defaults to benchmark.db in --data-dir)")
        action.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        if name == "ingest":
            action.add_argument("--lab", type=Path, action="append", required=True)
            action.add_argument("--weights-file", type=Path)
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
                    result = {"tables": counts(conn), "database_bytes": path.stat().st_size,
                              "latest": history.summary(history.latest_rows(runs).values())}
                else:
                    index = history.CommitHistory(get_catalog(conn), runs, get_commits(conn))
                    result = index.timeline() if args.command == "commits" else index.compare(args.base, args.head)
            print(json_text(result, pretty=True))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
