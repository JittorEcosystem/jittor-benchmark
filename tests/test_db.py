"""Database and HTTP contracts for compacted CUDA benchmark results."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
import subprocess
from threading import Thread
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from dashboard import db, live
from dashboard.server import make_server

PAST = 1_700_000_000
UNKNOWN = "e" * 40
CATALOG = [
    {"case": "inference", "workload_mode": "infer", "group": "cv"},
    {"case": "gpt2-r1", "workload_mode": "train", "group": "nlp", "training_model": "gpt2", "ranks": 1},
    {"case": "gpt2-r2", "workload_mode": "train", "group": "nlp", "training_model": "gpt2", "ranks": 2},
]


def raw_result(sha, cases, *, verified=True):
    rows, comparisons = [], []
    for case, candidate in cases.items():
        for mode, latency in (("eager", 3), ("compiled", 2), ("jittor", candidate)):
            runtime = "torch" if mode != "jittor" else "jittor"
            rows.append({
                "case": case, "runtime": runtime, "round": 1, "status": "ok",
                "median_s": latency / 1000, "gpu": "test card",
                **({"torch_mode": mode, "torch_version": "1.0"} if runtime == "torch" else
                   {"jittor_sha": sha, "jittor_dirty": False, "jittor_cuda_version": "12.8"}),
            })
        good = {"comparable": True, "parity": True}
        comparisons.append({
            "case": case, "round": 1, "torch_baseline_ms": 2, "torch_baseline_mode": "compiled",
            "jittor_over_torch": candidate / 2, "parity": True, "torch_compile_check": good,
            "jittor_checks": {"jittor": good},
        })
    return {
        "meta": {"gpu_exclusivity": {"verified": verified, "gpu_uuids": ["GPU-test"], "slurm_job_id": "99"},
                 "state": "completed", "planned": list(cases), "planned_rounds": dict.fromkeys(cases, 1)},
        "runs": rows, "comparisons": comparisons,
    }


def put_run(root, name, when, document):
    path = root / "cuda-ecosystem-benchmark" / "test-plan" / name / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))
    os.utime(path, (when, when))
    return path


@pytest.fixture
def source_repo(tmp_path):
    repo = tmp_path / "jittor"
    package = repo / "python/jittor"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    git = ["git", "-C", str(repo), "-c", "user.name=Benchmark Test", "-c", "user.email=benchmark@example.test"]
    subprocess.run([*git, "add", "."], check=True)
    env = {**os.environ, "GIT_AUTHOR_DATE": "2023-06-01T09:00:00+00:00",
           "GIT_COMMITTER_DATE": "2023-06-02T09:00:00+00:00"}
    subprocess.run([*git, "commit", "--quiet", "-m", "CUDA test baseline"], env=env, check=True)
    sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return repo, sha


@pytest.fixture
def imported(tmp_path, source_repo):
    repo, sha = source_repo
    primary = tmp_path / "archive" / "_state"
    secondary = tmp_path / "lab" / "_state"
    base = raw_result(sha, {"inference": 2, "gpt2-r1": 5, "gpt2-r2": 3})
    head = raw_result(UNKNOWN, {"inference": 1, "gpt2-r1": 4})
    base_report = put_run(primary, "bootstrap", PAST, base)
    put_run(secondary, "head", PAST + 20, head)
    put_run(secondary, "ad-hoc", PAST + 30, raw_result(UNKNOWN, {"inference": 0.5}, verified=False))
    plan = base_report.parent.parent
    (plan / "baseline-matrix.json").write_text(json.dumps({"bootstrap": list(base["meta"]["planned"]), "lanes": {}}))
    (plan / "bootstrap.sha").write_text(sha)
    directory = tmp_path / "data"
    directory.mkdir()
    (directory / "catalog.json").write_text(json.dumps(CATALOG))
    weights = tmp_path / "weights.json"
    weights.write_text('{"gpt2": 50, "inference": 5}')
    path = directory / "benchmark.db"
    options = {"weights_file": weights, "jittor_root": repo}
    assert db.ingest(path, directory, [primary.parent, secondary.parent], **options) == 3
    return path, directory, primary, secondary, sha, options


def test_ingest_catalog_metadata_and_idempotent_upsert(imported):
    path, directory, first, second, sha, options = imported
    expected = live.snapshot([first, second], CATALOG)
    with db.connect(path) as conn:
        snapshot = db.snapshot(conn)
        assert {key: snapshot[key] for key in expected} == expected
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA freelist_count").fetchone()[0] == 0
        assert not list(conn.execute("PRAGMA foreign_key_check"))
        assert db.counts(conn) == dict(meta=3, catalog=3, commits=2, runs=3, case_runs=6, mode_metrics=18, priorities=2)
        known, missing = db.get_commits(conn)
        assert known["sha"] == sha and known["subject"] == "CUDA test baseline"
        assert known["committed_at"] - known["author_date"] == 86_400
        assert missing["sha"] == UNKNOWN and missing["author_date"] is None
        assert missing["committed_at"] == missing["first_seen"] == PAST + 20
        assert missing["last_seen"] == PAST + 30
    records = directory / "runs.jsonl"
    original = records.read_bytes()
    db.ingest(path, directory, [first, second], **options)
    assert records.read_bytes() == original
    run_ids = [json.loads(line)["id"] for line in original.splitlines()]
    assert run_ids == sorted(set(run_ids))

    reduced = raw_result(UNKNOWN, {"inference": 9})
    reduced["runs"].pop(0)
    put_run(second, "head", PAST + 40, reduced)
    db.ingest(path, directory, [first, second], **options)
    put_run(second, "head", PAST + 39, raw_result(UNKNOWN, {"inference": 1, "gpt2-r2": 1}))
    db.ingest(path, directory, [first, second], **options)
    with db.connect(path) as conn:
        snapshot = db.snapshot(conn)
        assert len(snapshot["runs"]) == 3
        head = snapshot["runs"][0]
        assert len(head["cases"]) == 1 and "eager" not in head["cases"][0]["modes"]
        assert head["updated"] == PAST + 40
        assert db.counts(conn)["mode_metrics"] == 14


def test_rebuild_export_is_deterministic_and_replaces_invalid_database(imported, tmp_path):
    path, directory, _, _, _, _ = imported
    with db.connect(path) as conn:
        original = db.snapshot(conn), db.get_commits(conn)
    rebuilt = tmp_path / "reconstructed.db"
    rebuilt.write_text("merge conflict")
    assert db.rebuild(rebuilt, directory) == 3
    with db.connect(rebuilt) as conn:
        assert (db.snapshot(conn), db.get_commits(conn)) == original
    binary = rebuilt.read_bytes()
    db.rebuild(rebuilt, directory)
    assert rebuilt.read_bytes() == binary
    for name in db.DATA_FILES:
        original_file = (directory / name).read_bytes()
        db.export(rebuilt, directory)
        assert (directory / name).read_bytes() == original_file

    (directory / "runs.jsonl").write_text("<<<<<<< invalid\n")
    with pytest.raises(ValueError):
        db.rebuild(rebuilt, directory)
    assert rebuilt.read_bytes() == binary


def test_priority_writes_serialize_and_keep_json_in_sync(imported):
    path, directory, *_ = imported
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda n: db.update_weight(path, directory, f"model-{n}", n + 1), range(10)))
    db.update_weight(path, directory, "inference", 0)
    with db.connect(path) as conn:
        weights = db.get_weights(conn)
        assert weights == db.read_file(directory / "priorities.json")
        assert len(weights) == 11 and "inference" not in weights


@contextmanager
def http_server(path, **kwargs):
    opener = build_opener(ProxyHandler({}))
    with make_server("127.0.0.1", 0, path, **kwargs) as server:
        root = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, body=None, headers=None):
            headers = {} if headers is None else headers.copy()
            payload = None if body is None else json.dumps(body).encode()
            if body is not None:
                headers["Content-Type"] = "application/json"
            with opener.open(Request(root + path, payload, headers), timeout=5) as response:
                return response.read() if path == "/" else json.load(response)

        try:
            yield request, root
        finally:
            server.shutdown()
            thread.join()


def test_dashboard_api_results_history_compare_and_priorities(imported, tmp_path):
    path, directory, _, _, sha, _ = imported
    with http_server(path) as (get, url):
        assert b"history-panel" in get("/")
        with db.connect(path) as conn:
            assert get("/api/results") == db.snapshot(conn)
        assert [row["sha"] for row in get("/api/commits")] == [sha, UNKNOWN]
        latest = get("/api/commits")[-1]
        assert latest["presets_tested"] == 2
        assert latest["official_count"] == 2
        assert latest["cumulative_official_count"] == 3 and latest["cumulative_faster"] == 1
        assert latest["cumulative_geomean_speedup"] == pytest.approx((2 * 0.5 * (2 / 3)) ** (1 / 3))
        past = get("/api/history?case=inference")
        assert past[-1]["jittor_ms"] == 1 and past[-1]["speedup"] == 2
        assert past[-1]["delta_ms_pct"] == -50 and past[-1]["status"] == "complete"
        model = get("/api/history?model=gpt2")
        assert model == get("/api/history?case=gpt2")
        assert {row["case"] for row in model} == {"gpt2-r1", "gpt2-r2"}
        assert model[-1]["delta_ms_pct"] == pytest.approx(-20)
        chosen = f"/api/compare?base={sha[:9]}&head={UNKNOWN}"
        diff = get(chosen)
        assert diff["summary"] == dict(improved=2, regressed=0, unchanged=0, unavailable=1,
                                       presets_tested_in_both=2, official_pairs=2)
        assert diff["rows"][-1]["coverage"] == "base-only"
        assert diff["rows"][0]["jittor_speedup_change_pct"] == 100
        assert diff["rows"][0]["vs_torch_delta"] == 1
        for bad in ("/api/history?case=gpt2&case=inference", "/api/history?case=absent", "/api/compare?base=unknown"):
            with pytest.raises(HTTPError) as error:
                get(bad)
            assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            get("/api/priorities", {"model": "gpt2", "weight": 40}, {"Origin": "https://example.test"})
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            get("/api/priorities", {"model": "gpt2", "weight": True})
        assert error.value.code == 400
        priorities = get("/api/priorities", {"model": "gpt2", "weight": 40}, {"Origin": url})
        assert priorities == get("/api/priorities") == get("/api/results")["priorities"]
        assert priorities["weights"]["gpt2"] == db.read_file(directory / "priorities.json")["gpt2"] == 40
        reference = [get(endpoint) for endpoint in ("/api/results", "/api/commits", "/api/history?model=gpt2", chosen)]
    rebuilt = tmp_path / "after-rebuild.db"
    db.rebuild(rebuilt, directory)
    with http_server(rebuilt) as (get, _):
        assert reference == [get(endpoint) for endpoint in ("/api/results", "/api/commits", "/api/history?model=gpt2", chosen)]


def test_live_overlay_uses_newer_runs_and_never_writes_db(imported):
    path, directory, first, second, _, _ = imported
    overlay_sha = "f" * 40
    put_run(second, "head", PAST + 100, raw_result(overlay_sha, {"gpt2-r2": 1}))
    with http_server(path, labs=(second,)) as (get, _):
        snapshot = get("/api/results")
        assert len(snapshot["runs"]) == 3
        assert snapshot["runs"][0]["cases"][0]["sha"] == overlay_sha
        assert get("/api/commits")[-1]["sha"] == overlay_sha
    with db.connect(path) as conn:
        assert db.get_runs(conn)[0]["cases"][0]["sha"] == UNKNOWN
        assert all(commit["sha"] != overlay_sha for commit in db.get_commits(conn))


def test_opinfo_ingest_rebuild_and_api(imported, tmp_path):
    path, directory, _, _, sha, _ = imported
    raw = {
        "meta": {
            "run_id": "opinfo-cuda-fp32-medium-test",
            "total": 4,
            "device": "cuda",
            "dtype": "float32",
            "scale": "medium",
            "execution_mode": "eager",
            "finished_at": PAST + 50,
            "sha": sha,
            "dirty": False,
            "gpu": "Test GPU",
            "torch_version": "2.11.0+cu128",
            "jittor_version": "2.0.2",
            "jittor_cuda": "12.8",
            "gpu_exclusivity": {"verified": True, "gpu_uuids": ["GPU-test"]},
        },
        "compared": [
            {"name": "add", "domain": "pointwise_binary", "shape": "(1024, 1024)",
             "torch_ms": 0.2, "jittor_ms": 0.1, "jittor_first_ms": 12.0, "ratio": 0.5, "speedup": 2.0, "agree": True},
            {"name": "svd", "domain": "linalg", "shape": "(64, 64)",
             "torch_ms": 1.0, "jittor_ms": 2.0, "jittor_first_ms": 25.0, "ratio": 2.0, "speedup": 0.5, "agree": False},
        ],
        "skipped": [{"name": "skip_op", "domain": "linalg", "reason": "no recipe"}],
        "errors": [{"name": "err_op", "domain": "fft", "runtime": "jittor", "error": "boom"}],
    }
    report_file = tmp_path / "opinfo_results.json"
    report_file.write_text(json.dumps(raw), encoding="utf-8")
    assert db.ingest_opinfo_file(path, directory, report_file) == 1
    assert (directory / "opinfo_runs.jsonl").is_file()
    with db.connect(path) as conn:
        assert db.opinfo_counts(conn) == {"opinfo_runs": 1, "opinfo_results": 4}
        runs = db.get_opinfo_runs(conn)
        assert len(runs) == 1
        summary = runs[0]["summary"]
        assert summary["compared"] == 2 and summary["faster"] == 1 and summary["slower"] == 1
        assert summary["mismatches"] == 1 and summary["skipped"] == 1 and summary["errors"] == 1
        assert summary["geomean_speedup"] == pytest.approx(1.0)
        assert len(summary["domains"]) == 3
    with http_server(path) as (get, _):
        html = get("/")
        assert b"operators-panel" in html and b"opinfo-heading" in html
        api = get("/api/opinfo")
        assert len(api["runs"]) == 1 and api["runs"][0]["id"] == "opinfo-cuda-fp32-medium-test"
        assert api["runs"][0]["gpu_exclusive"] is True
    rebuilt = tmp_path / "rebuilt-opinfo.db"
    db.rebuild(rebuilt, directory)
    with db.connect(rebuilt) as conn:
        assert db.get_opinfo_runs(conn) == api["runs"]
