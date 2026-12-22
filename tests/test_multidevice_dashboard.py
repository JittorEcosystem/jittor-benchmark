"""Tests for multi-device (CUDA + Ascend NPU) dashboard isolation and ingestion."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import urlopen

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
    return {
        "meta": {
            "device": "npu", "gpu": "Ascend 910B3", "commit": "d4582f6e7c",
            "dirty": False, "finished_at": 1700000200.0,
        },
        "results": [
            {"workload": "qwen3_prefill", "runtime": "torch", "status": "ok", "median_ms": 70.0, "first_ms": 200.0, "value": 1.0, "dtype": "bfloat16", "torch_version": "2.11.0+cpu", "peak_memory_bytes": 2 * (1024 ** 3)},
            {"workload": "qwen3_prefill", "runtime": "jittor", "status": "ok", "median_ms": 35.0, "first_ms": 400.0, "value": 1.001, "dtype": "bfloat16", "jittor_version": "2.0.0", "cpu_fallbacks": 0, "peak_memory_bytes": 1.8 * (1024 ** 3)},
        ],
    }


def _sample_opinfo(device, gpu, run_id, t_ms, j_ms):
    return {
        "meta": {
            "run_id": run_id, "device": device, "gpu": gpu, "dtype": "bfloat16",
            "scale": "medium", "execution_mode": "eager", "sha": "d4582f6e7c",
            "dirty": False, "finished_at": 1700000300.0, "total": 1,
            "protocol": "opinfo-single-w8-r10",
            "gpu_exclusivity": {"verified": True},
        },
        "compared": [
            {"name": "abs", "domain": "pointwise_unary", "shape": "(1024,)", "torch_ms": t_ms, "jittor_ms": j_ms, "jittor_first_ms": j_ms * 5, "speedup": t_ms / j_ms, "agree": True},
        ],
        "skipped": [],
        "errors": [],
    }


class MultiDeviceDashboardTests(unittest.TestCase):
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

            # Ingest Ascend torch_compat run + evidence
            tc_file = root / "results.json"
            ev_file = root / "evidence.json"
            tc_file.write_text(json.dumps(_sample_npu_torch_compat_doc()), encoding="utf-8")
            ev_file.write_text(json.dumps({
                "device_type": "npu", "exclusive": True, "cann_version": "8.5.0",
                "npus": [{"id": 0, "name": "Ascend 910B3"}],
            }), encoding="utf-8")
            db.ingest_torch_compat_file(
                db_path, data_dir, tc_file, evidence_file=ev_file,
                run_id="ascend-run-1", name="Ascend Qwen3 Eager",
                platform="ascend-910b3", protocol="paired-eager",
            )

            # Ingest CUDA + Ascend OpInfo runs
            cuda_op = root / "op_cuda.json"
            npu_op = root / "op_npu.json"
            cuda_op.write_text(json.dumps(_sample_opinfo("cuda", "RTX 4090", "op-cuda-1", 0.1, 0.08)), encoding="utf-8")
            npu_op.write_text(json.dumps(_sample_opinfo("npu", "Ascend 910B3", "op-npu-1", 0.2, 0.1)), encoding="utf-8")
            db.ingest_opinfo_file(db_path, data_dir, cuda_op)
            db.ingest_opinfo_file(db_path, data_dir, npu_op)

            # Rebuild roundtrip preserves both platforms cleanly
            db.rebuild(db_path, data_dir)

            srv = server.make_server("127.0.0.1", 0, db_path, data_dir=data_dir)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Default /api/results returns ONLY CUDA (zero Ascend leakage)
                with urlopen(f"http://127.0.0.1:{port}/api/results") as r:
                    cuda_res = json.loads(r.read())
                self.assertEqual(cuda_res["active_platform"], "cuda")
                self.assertEqual([run["id"] for run in cuda_res["runs"]], ["cuda-run-1"])
                self.assertEqual(len(cuda_res["platforms"]), 2)

                # Ascend /api/results?platform=ascend-910b3 returns ONLY Ascend with paired speedup = 2.0
                with urlopen(f"http://127.0.0.1:{port}/api/results?platform=ascend-910b3") as r:
                    npu_res = json.loads(r.read())
                self.assertEqual(npu_res["active_platform"], "ascend-910b3")
                self.assertEqual([run["id"] for run in npu_res["runs"]], ["ascend-run-1"])
                case = npu_res["runs"][0]["cases"][0]
                self.assertIsNone(case["official"])  # strict 3-way untouched!
                self.assertIsNotNone(case["paired"])
                self.assertAlmostEqual(case["paired"]["speedup"], 2.0, places=4)

                # OpInfo platform filtering strictly isolates CUDA vs Ascend
                with urlopen(f"http://127.0.0.1:{port}/api/opinfo?platform=ascend-910b3") as r:
                    op_npu_res = json.loads(r.read())
                self.assertEqual([run["id"] for run in op_npu_res["runs"]], ["op-npu-1"])
                with urlopen(f"http://127.0.0.1:{port}/api/opinfo?platform=cuda") as r:
                    op_cuda_res = json.loads(r.read())
                self.assertEqual([run["id"] for run in op_cuda_res["runs"]], ["op-cuda-1"])

                # Commit timelines are strictly isolated by platform
                with urlopen(f"http://127.0.0.1:{port}/api/commits?platform=cuda") as r:
                    c_cuda = json.loads(r.read())
                with urlopen(f"http://127.0.0.1:{port}/api/commits?platform=ascend-910b3") as r:
                    c_npu = json.loads(r.read())
                self.assertEqual([c["sha"] for c in c_cuda], ["aaaaaaaaaaaa"])
                self.assertEqual([c["sha"] for c in c_npu], ["d4582f6e7c"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
