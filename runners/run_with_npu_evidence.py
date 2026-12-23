#!/usr/bin/env python3
"""Run a benchmark command while proving Ascend NPU exclusivity via npu-smi."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15)


def parse_npu_smi():
    """Return (npus, processes) parsed from `npu-smi info`."""
    output = command("npu-smi", "info")
    npus = []
    processes = []
    in_proc = False
    for line in output.splitlines():
        if "Process id" in line and "Process name" in line:
            in_proc = True
            continue
        if not in_proc:
            m = re.match(r"^\|\s*(\d+)\s+(\S+)\s+\|\s*(\S+)\s+\|", line)
            if m:
                npus.append({
                    "id": int(m.group(1)),
                    "name": f"Ascend {m.group(2)}",
                    "health": m.group(3),
                })
        else:
            if "No running processes" in line:
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 4 and cells[1].isdigit():
                npu_chip = cells[0].split()
                if npu_chip and npu_chip[0].isdigit():
                    mem_tok = cells[3].split()[0] if cells[3] else "0"
                    processes.append({
                        "npu_id": int(npu_chip[0]),
                        "pid": int(cells[1]),
                        "name": cells[2],
                        "memory_mib": int(mem_tok) if mem_tok.isdigit() else 0,
                    })
    return npus, processes


def detect_cann_version():
    for cand in (
        Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info"),
    ):
        try:
            if cand.is_file():
                for line in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("version="):
                        return line.split("=", 1)[1].strip()
        except OSError:
            pass
    return None


def visible_npu_ids(npus):
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("ASCEND_VISIBLE_DEVICES")
    if not raw:
        return {n["id"] for n in npus}
    ids = set()
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            ids.add(int(part))
    return ids


def pid_is_ours(pid, child_pid):
    if pid in (os.getpid(), child_pid):
        return True
    try:
        cur = pid
        for _ in range(32):
            stat = Path(f"/proc/{cur}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            if ppid in (os.getpid(), child_pid):
                return True
            if ppid <= 1:
                break
            cur = ppid
        return False
    except FileNotFoundError:
        return None
    except OSError:
        return False


def write_json(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def git_identity(root):
    if not root or not Path(root).is_dir():
        return None, None
    try:
        sha = command("git", "-C", str(root), "rev-parse", "HEAD").strip()
        patch = subprocess.check_output(["git", "-C", str(root), "diff", "--binary", "HEAD"], timeout=30)
        return sha, sha256(patch).hexdigest()
    except Exception:
        return None, None


def main(output, program):
    npus, _ = parse_npu_smi()
    target_ids = visible_npu_ids(npus)
    selected = [n for n in npus if n["id"] in target_ids]
    if not selected:
        raise RuntimeError(f"No visible Ascend NPUs matched {sorted(target_ids)}")
    expected_count = int(os.environ.get("BENCH_EXPECTED_NPUS", "0"))
    if expected_count and len(selected) != expected_count:
        raise RuntimeError(f"Expected {expected_count} NPU(s), got {len(selected)}")

    jittor_sha, jittor_diff = git_identity(os.environ.get("JITTOR_ROOT"))
    bench_sha = os.environ.get("BENCHMARK_SOURCE_SHA")
    bench_diff = os.environ.get("BENCHMARK_DIFF_SHA256")
    if not bench_sha:
        bench_sha, bench_diff = git_identity(Path(__file__).resolve().parents[1])

    evidence = {
        "backend": "acl",
        "device_type": "npu",
        "exclusive_mode": "npu-node-idle",
        "node": socket.gethostname(),
        "npus": selected,
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "cann_version": detect_cann_version(),
        "jittor_sha": jittor_sha,
        "jittor_diff_sha256": jittor_diff,
        "benchmark_sha": bench_sha,
        "benchmark_diff_sha256": bench_diff,
        "samples": [],
        "foreign_processes": [],
    }
    evidence_path = output.parent / f"{output.name}-npu-evidence.json"

    def sample(require_idle=False, child_pid=None):
        _, procs = parse_npu_smi()
        seen = []
        for proc in procs:
            if proc["npu_id"] not in target_ids:
                continue
            owner = pid_is_ours(proc["pid"], child_pid)
            rec = {**proc, "in_allocation": owner}
            seen.append(rec)
            if require_idle or owner is not True:
                evidence['foreign_processes'].append(rec)
        evidence["samples"].append({
            "at": datetime.now(timezone.utc).isoformat(),
            "processes": seen,
        })

    sample(require_idle=True)
    if evidence['foreign_processes']:
        evidence["exclusive"] = False
        evidence["reason"] = "NPU was not idle before benchmark start"
        write_json(evidence_path, evidence)
        raise RuntimeError("Foreign process on target NPU(s): " + repr(evidence["foreign_processes"]))

    child = subprocess.Popen(program)
    interrupted = False
    try:
        while True:
            try:
                rc = child.wait(timeout=2.0)
                break
            except subprocess.TimeoutExpired:
                sample(require_idle=False, child_pid=child.pid)
    except KeyboardInterrupt:
        interrupted = True
        child.send_signal(signal.SIGINT)
        rc = child.wait()

    sample(require_idle=True)
    evidence["returncode"] = rc
    evidence["interrupted"] = interrupted
    evidence["exclusive"] = (
        rc == 0
        and len(evidence["samples"]) >= 2
        and (not evidence['foreign_processes'])
        and (not interrupted)
    )
    write_json(evidence_path, evidence)
    opinfo_json = output.parent / "opinfo_results.json"
    if opinfo_json.is_file():
        try:
            doc = json.loads(opinfo_json.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("meta"), dict):
                doc["meta"]["gpu_exclusivity"] = evidence
                write_json(opinfo_json, doc)
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Usage: run_with_npu_evidence.py <output-prefix> <command> [args...]")
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:]))
