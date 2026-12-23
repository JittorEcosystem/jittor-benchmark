"""Tests for multi-device (CUDA + Ascend NPU) dashboard isolation, migration, and ingestion."""

import ast
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from dashboard import db, history, priorities, server


def _sample_catalog():
    return [
        {"case": "qwen3_prefill", "group": "stock", "workload_mode": "infer", "ranks": 1, "spec": {"dtype": "bfloat16"}},
        {"case": "qwen3_train_bf16", "group": "stock", "workload_mode": "train", "ranks": 1, "training_model": "qwen3", "spec": {"dtype": "bfloat16"}},
    ]


def _sample_cuda_run():
    row = {
        "case": "qwen3_prefill", "round": 1, "gpu_exclusive": True,
        "workload_mode": "infer", "ranks": 1, "statistic": "median",
        "baseline": "compiled", "baseline_ms": 10.0, "ratio": 0.8,
        "parity": True, "compiled_parity": True, "jittor_selected_mode": "jittor_compiled",
        "strategy": None, "finished_at": 1700000100.0, "sha": "aaaaaaaaaaaa", "dirty": False,
        "torch_version": "2.11.0+cu128", "jittor_version": "2.0.2", "jittor_cuda_version": "12.8",
        "spec": {"dtype": "bfloat16"},
        "modes": {
            "eager": {"status": "ok", "ms": 12.0, "execution": "eager", "gpu": "NVIDIA GeForce RTX 4090", "comparable": True, "parity": True, "parity_details": None},
            "compiled": {"status": "ok", "ms": 10.0, "execution": "compiled", "gpu": "NVIDIA GeForce RTX 4090", "comparable": True, "parity": True, "parity_details": None},
            "jittor": {"status": "ok", "ms": 8.0, "execution": "cuda-graph", "gpu": "NVIDIA GeForce RTX 4090", "comparable": True, "parity": True, "parity_details": None},
        },
        "official": {"baseline": "compiled", "baseline_ms": 10.0, "speedup": 1.25},
    }
    return {
        "id": "cuda-run-1", "name": "CUDA Run 1", "updated": 1700000100.0,
        "state": "finished", "finished_cases": 1, "planned": ["qwen3_prefill"],
        "planned_rounds": {"qwen3_prefill": 1}, "current": None,
        "versions": {"torch": "2.11.0+cu128", "jittor": "2.0.2", "jittor_cuda": "12.8"},
        "cases": [row],
    }


def _sample_npu_torch_compat_doc():
    """Matches real benchmarks/torch_compat/run.py results.json schema."""
    return {
        "meta": {
            "device": "npu", "gpu": "910B3 (npu 0)", "commit": "d4582f6e7c",
            "dirty": False, "finished": "2026-12-22T19:50:11",
        },
        "results": [
            {
                "workload": "qwen3_prefill", "runtime": "torch", "status": "ok",
                "device": "npu", "observed_device": "npu", "mode": "infer", "dtype": "bfloat16",
                "median_s": 0.070, "first_step_s": 0.200, "setup_s": 10.0,
                "values": [1.0, -0.5, 0.25], "versions": {"torch": "2.11.0+cpu", "torch_npu": "2.11.0"},
                "peak_device_bytes": 2 * (1024 ** 3),
            },
            {
                "workload": "qwen3_prefill", "runtime": "jittor", "status": "ok",
                "device": "npu", "observed_device": "npu", "mode": "infer", "dtype": "bfloat16",
                "median_s": 0.035, "first_step_s": 0.400, "setup_s": 8.0,
                "values": [1.001, -0.499, 0.251], "versions": {"jittor": "2.0.0"},
                "fallbacks": 0, "peak_device_bytes": int(1.8 * (1024 ** 3)),
            },
        ],
    }


def _valid_npu_evidence():
    return {
        "device_type": "npu", "exclusive": True, "returncode": 0,
        "interrupted": False, "foreign_processes": [],
        "samples": [{"at": "t0", "processes": []}, {"at": "t1", "processes": []}],
        "cann_version": "8.5.0",
        "npus": [{"id": 0, "name": "Ascend 910B3"}],
    }


def _sample_opinfo(device, gpu, run_id, t_ms, j_ms, protocol="opinfo-single-w8-r10"):
    return {
        "meta": {
            "run_id": run_id, "device": device, "gpu": gpu, "dtype": "bfloat16",
            "scale": "medium", "execution_mode": "eager", "sha": "d4582f6e7c",
            "dirty": False, "finished_at": 1700000300.0, "total": 1,
            "protocol": protocol,
            "gpu_exclusivity": {"verified": True},
        },
        "compared": [
            {"name": "abs", "domain": "pointwise_unary", "shape": "(1024,)", "torch_ms": t_ms, "jittor_ms": j_ms, "jittor_first_ms": j_ms * 5, "speedup": t_ms / j_ms, "agree": True},
        ],
        "skipped": [],
        "errors": [],
    }


class MultiDeviceDashboardTests(unittest.TestCase):
    def test_v1_to_v2_incremental_migration(self):
        v1_schema = """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
        CREATE TABLE catalog (case_id TEXT PRIMARY KEY, ord INTEGER NOT NULL, group_name TEXT, workload_mode TEXT, ranks INTEGER, training_model TEXT, payload_json TEXT NOT NULL);
        CREATE TABLE commits (sha TEXT PRIMARY KEY, short_sha TEXT NOT NULL, committed_at REAL, subject TEXT, first_seen REAL, last_seen REAL, author_date REAL);
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, name TEXT NOT NULL, updated REAL NOT NULL, state TEXT, finished_cases INTEGER NOT NULL, planned_json TEXT, planned_rounds_json TEXT, current_json TEXT, torch_version TEXT, jittor_version TEXT, jittor_cuda TEXT);
        CREATE TABLE case_runs (run_id TEXT NOT NULL, case_id TEXT NOT NULL, round INTEGER NOT NULL, gpu_exclusive INTEGER NOT NULL, workload_mode TEXT, ranks INTEGER, statistic TEXT, baseline TEXT, baseline_ms REAL, ratio REAL, parity INTEGER, compiled_parity INTEGER, jittor_selected_mode TEXT, batch_per_gpu INTEGER, strategy TEXT, finished_at REAL, sha TEXT, dirty INTEGER, torch_version TEXT, jittor_version TEXT, jittor_cuda TEXT, spec_json TEXT, official_json TEXT, ord INTEGER NOT NULL, optional_keys INTEGER NOT NULL, PRIMARY KEY (run_id, case_id, round));
        CREATE TABLE mode_metrics (run_id TEXT NOT NULL, case_id TEXT NOT NULL, round INTEGER NOT NULL, mode TEXT NOT NULL, status TEXT, ms REAL, execution TEXT, error TEXT, gpu TEXT, graphs INTEGER, peak_vram_gb REAL, compile_warmup_s REAL, setup_s REAL, comparable INTEGER, parity INTEGER, parity_details_json TEXT, PRIMARY KEY (run_id, case_id, round, mode));
        CREATE TABLE priorities (model TEXT PRIMARY KEY, weight REAL NOT NULL);
        CREATE TABLE opinfo_runs (run_id TEXT PRIMARY KEY, name TEXT NOT NULL, updated REAL NOT NULL, sha TEXT, dirty INTEGER, device TEXT, dtype TEXT, scale TEXT, execution_mode TEXT, gpu TEXT, gpu_exclusive INTEGER NOT NULL, torch_version TEXT, jittor_version TEXT, jittor_cuda TEXT, total INTEGER NOT NULL, compared_count INTEGER NOT NULL, skipped_count INTEGER NOT NULL, error_count INTEGER NOT NULL, meta_json TEXT NOT NULL);
        CREATE TABLE opinfo_results (run_id TEXT NOT NULL, op_name TEXT NOT NULL, domain TEXT NOT NULL, shape TEXT, status TEXT NOT NULL, torch_ms REAL, jittor_ms REAL, jittor_first_ms REAL, speedup REAL, agree INTEGER, error TEXT, reason TEXT, runtime TEXT, ord INTEGER NOT NULL, PRIMARY KEY (run_id, op_name));
        """
        cx = sqlite3.connect(":memory:")
        cx.row_factory = sqlite3.Row
        cx.executescript(v1_schema)
        cx.execute("INSERT INTO runs VALUES ('legacy-cuda-1','Legacy',100.0,'finished',0,'[]','{}',NULL,'2.11','2.0','12.8')")
        db.ensure_schema(cx)
        row = cx.execute("SELECT platform, backend, protocol FROM runs WHERE run_id = 'legacy-cuda-1'").fetchone()
        self.assertEqual(tuple(row), ("cuda", "cuda", "official-three-way"))
        # Cross-platform run_id overwrite must be rejected
        with self.assertRaises(ValueError):
            db.store_runs(cx, [{
                "id": "legacy-cuda-1", "name": "Hijack", "updated": 200.0, "state": "finished",
                "finished_cases": 0, "planned": [], "planned_rounds": {}, "current": None,
                "versions": {"torch": "2.11", "jittor": "2.0", "jittor_cuda": "8.5"},
                "platform": "ascend-910b3", "cases": [],
            }])

    def test_unverified_and_failed_evidence_rejected(self):
        doc_no_parity = {
            "meta": {"device": "npu"},
            "results": [
                {"workload": "x", "runtime": "torch", "status": "ok", "median_s": 0.02},
                {"workload": "x", "runtime": "jittor", "status": "ok", "median_s": 0.01},
            ],
        }
        run = db._normalize_torch_compat_run(doc_no_parity, evidence=_valid_npu_evidence())
        self.assertIsNone(run["cases"][0]["paired"])
        self.assertIsNone(run["cases"][0]["modes"]["jittor"]["parity"])

        bad_ev = dict(_valid_npu_evidence(), returncode=1)
        run2 = db._normalize_torch_compat_run(_sample_npu_torch_compat_doc(), evidence=bad_ev)
        self.assertFalse(run2["cases"][0]["gpu_exclusive"])
        self.assertIsNone(run2["cases"][0]["paired"])

    def test_opinfo_regex_and_frontend_import(self):
        repo = Path(__file__).resolve().parents[1]
        op_src = (repo / "benchmarks/torch_compat/bench_opinfo.py").read_text(encoding="utf-8")
        self.assertNotIn("OK\x08", op_src)
        self.assertIn(r"OK\b", op_src)
        app_src = (repo / "dashboard/static/app.js").read_text(encoding="utf-8")
        self.assertRegex(app_src, r'import\s*\{[^}]*\beffectiveComparison\b[^}]*\}\s*from\s*"\.\/results\.mjs"')

    def test_platform_isolation_and_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            db_path = data_dir / "benchmark.db"
            (data_dir / "catalog.json").write_text(json.dumps(_sample_catalog()), encoding="utf-8")
            (data_dir / "priorities.json").write_text("{}", encoding="utf-8")
            (data_dir / "commits.json").write_text("[]", encoding="utf-8")
            (data_dir / "runs.jsonl").write_text(json.dumps(_sample_cuda_run()) + "\n", encoding="utf-8")
            db.rebuild(db_path, data_dir)

            tc_file = root / "results.json"
            ev_file = root / "evidence.json"
            tc_file.write_text(json.dumps(_sample_npu_torch_compat_doc()), encoding="utf-8")
            ev_file.write_text(json.dumps(_valid_npu_evidence()), encoding="utf-8")
            db.ingest_torch_compat_file(
                db_path, data_dir, tc_file, evidence_file=ev_file,
                run_id="ascend-run-1", name="Ascend Qwen3 Eager",
                platform="ascend-910b3", protocol="paired-eager",
            )

            cuda_op = root / "op_cuda.json"
            npu_op = root / "op_npu.json"
            npu_op_batch = root / "op_npu_batch.json"
            cuda_op.write_text(json.dumps(_sample_opinfo("cuda", "RTX 4090", "op-cuda-1", 0.1, 0.08)), encoding="utf-8")
            npu_op.write_text(json.dumps(_sample_opinfo("npu", "Ascend 910B3", "op-npu-1", 0.2, 0.1, "opinfo-single-w8-r10")), encoding="utf-8")
            npu_op_batch.write_text(json.dumps(_sample_opinfo("npu", "Ascend 910B3", "op-npu-2", 0.2, 0.05, "opinfo-batchx10-w8-r10")), encoding="utf-8")
            db.ingest_opinfo_file(db_path, data_dir, cuda_op)
            db.ingest_opinfo_file(db_path, data_dir, npu_op)
            db.ingest_opinfo_file(db_path, data_dir, npu_op_batch)

            db.rebuild(db_path, data_dir)

            srv = server.make_server("127.0.0.1", 0, db_path, data_dir=data_dir)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/results") as r:
                    cuda_res = json.loads(r.read())
                self.assertEqual(cuda_res["active_platform"], "cuda")
                self.assertEqual([run["id"] for run in cuda_res["runs"]], ["cuda-run-1"])
                self.assertEqual(len(cuda_res["platforms"]), 2)

                with urlopen(f"http://127.0.0.1:{port}/api/results?platform=ascend-910b3") as r:
                    npu_res = json.loads(r.read())
                self.assertEqual(npu_res["active_platform"], "ascend-910b3")
                self.assertEqual([run["id"] for run in npu_res["runs"]], ["ascend-run-1"])
                case = npu_res["runs"][0]["cases"][0]
                self.assertIsNone(case["official"])
                self.assertIsNotNone(case["paired"])
                self.assertAlmostEqual(case["paired"]["speedup"], 2.0, places=4)
                # Priorities marks qwen3_prefill done via paired speedup > 1 on Ascend!
                pending_models = [m["model"] for grp in npu_res["priorities"]["queue"] for m in grp["models"]]
                self.assertNotIn("qwen3_prefill", pending_models)

                # POST /api/priorities preserves Ascend platform
                req = Request(
                    f"http://127.0.0.1:{port}/api/priorities",
                    data=json.dumps({"model": "qwen3", "weight": 5, "platform": "ascend-910b3"}).encode(),
                    headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
                    method="POST",
                )
                with urlopen(req) as r:
                    post_prio = json.loads(r.read())
                self.assertEqual(post_prio["weights"]["qwen3"], 5)
                post_pending = [m["model"] for grp in post_prio["queue"] for m in grp["models"]]
                self.assertNotIn("qwen3_prefill", post_pending)

                # Default /api/opinfo defaults to cuda (not all), and protocol filter works even with platform=all
                with urlopen(f"http://127.0.0.1:{port}/api/opinfo") as r:
                    op_def = json.loads(r.read())
                self.assertEqual(op_def["active_platform"], "cuda")
                self.assertEqual([run["id"] for run in op_def["runs"]], ["op-cuda-1"])
                with urlopen(f"http://127.0.0.1:{port}/api/opinfo?platform=all&protocol=opinfo-batchx10-w8-r10") as r:
                    op_proto = json.loads(r.read())
                self.assertEqual([run["id"] for run in op_proto["runs"]], ["op-npu-2"])
                with urlopen(f"http://127.0.0.1:{port}/api/opinfo?platform=ascend-910b3") as r:
                    op_npu_res = json.loads(r.read())
                self.assertEqual(sorted(run["id"] for run in op_npu_res["runs"]), ["op-npu-1", "op-npu-2"])

                with urlopen(f"http://127.0.0.1:{port}/api/commits?platform=cuda") as r:
                    c_cuda = json.loads(r.read())
                with urlopen(f"http://127.0.0.1:{port}/api/commits?platform=ascend-910b3") as r:
                    c_npu = json.loads(r.read())
                self.assertEqual([c["sha"] for c in c_cuda], ["aaaaaaaaaaaa"])
                self.assertEqual([c["sha"] for c in c_npu], ["d4582f6e7c"])
            finally:
                srv.shutdown()
                srv.server_close()



    def test_opinfo_npu_evidence_agree_none_and_stochastic(self):
        # 1. OpInfo evidence using run_with_npu_evidence.py `exclusive` schema sets gpu_exclusive=True
        #    and preserves agree=None (neither True nor False)
        op_doc = {
            "meta": {
                "run_id": "op-npu-ev-1", "device": "npu", "gpu": "Ascend 910B3",
                "dtype": "bfloat16", "scale": "medium", "execution_mode": "eager",
                "finished_at": 1700000400.0, "total": 2,
                "protocol": "opinfo-single-w8-r10",
                "gpu_exclusivity": _valid_npu_evidence(),
            },
            "compared": [
                {"name": "det", "domain": "linalg", "shape": "(4,4)", "torch_ms": 0.2, "jittor_ms": 0.1, "agree": None},
                {"name": "abs", "domain": "pointwise", "shape": "(4,)", "torch_ms": 0.2, "jittor_ms": 0.1},
            ],
            "skipped": [],
            "errors": [],
        }
        norm_op = db.normalize_opinfo_document(op_doc)
        self.assertTrue(norm_op["gpu_exclusive"])
        by_name = {r["name"]: r for r in norm_op["results"]}
        self.assertIsNone(by_name["det"]["agree"])
        self.assertIsNone(by_name["abs"]["agree"])

        # 2. Stochastic torch_compat workload without values must NOT get verified paired
        stoch_doc = {
            "meta": {"device": "npu", "finished": "2026-12-22T20:00:00"},
            "results": [
                {"workload": "dropout_wk", "runtime": "torch", "status": "ok", "median_s": 0.01, "stochastic": True},
                {"workload": "dropout_wk", "runtime": "jittor", "status": "ok", "median_s": 0.01, "stochastic": True, "fallbacks": 0},
            ],
        }
        norm_st = db._normalize_torch_compat_run(stoch_doc, evidence=_valid_npu_evidence())
        self.assertIsNone(norm_st["cases"][0]["modes"]["jittor"]["parity"])
        self.assertIsNone(norm_st["cases"][0]["paired"])

if __name__ == "__main__":
    unittest.main()
