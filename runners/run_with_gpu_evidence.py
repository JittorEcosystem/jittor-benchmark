"""Record GPU allocation and process evidence around a benchmark and its warmup."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import signal
import subprocess
import sys


def command(*args):
    return subprocess.check_output(args, text=True, timeout=12)


def inventory(query, fields, devices=None):
    args = ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"]
    if devices:
        args.extend(["-i", devices])
    output = command(*args)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def write_json(path, data):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def process_in_allocation(pid, job_id):
    try:
        cgroups = Path(f"/proc/{pid}/cgroup").read_text()
    except FileNotFoundError:
        return None
    except OSError:
        return False
    return re.search(rf"/job_{re.escape(job_id)}(?:/|\.scope|$)", cgroups, flags=re.MULTILINE) is not None


def git_identity():
    root = os.environ["JITTOR_ROOT"]
    sha = command("git", "-C", root, "rev-parse", "HEAD").strip()
    patch = subprocess.check_output(["git", "-C", root, "diff", "--binary", "HEAD"], timeout=30)
    return sha, sha256(patch).hexdigest()


def main(output, program):
    job_id = os.environ.get("SLURM_JOB_ID")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    fields = "index,uuid,name,driver_version,memory.total"
    gpus = inventory("gpu", fields, devices=None if job_id else visible)
    expected_count = int(os.environ.get("BENCH_EXPECTED_GPUS", "0"))
    if job_id:
        allocation = command("scontrol", "show", "job", "-o", job_id).strip()
        tres = re.search(r"\bAllocTRES=(\S+)", allocation)
        expected = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", tres[1]) if tres else None
        if expected and len(gpus) != int(expected[1]) and os.environ.get("SLURM_JOB_GPUS"):
            gpus = inventory("gpu", fields, devices=os.environ["SLURM_JOB_GPUS"])
        if not expected or int(expected[1]) != len(gpus):
            raise RuntimeError("The visible GPUs do not match the Slurm allocation")
        if process_in_allocation(os.getpid(), job_id) is not True:
            raise RuntimeError("The benchmark launcher is outside the allocated job cgroup")
        exclusive_mode = "slurm"
    else:
        if os.environ.get("ALLOW_LOGIN_NODE_EXCLUSIVE") != "1":
            raise RuntimeError("SLURM_JOB_ID is required unless ALLOW_LOGIN_NODE_EXCLUSIVE=1")
        allocation = f"login-node-exclusive node={socket.gethostname()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
        exclusive_mode = "login-node-idle"

    uuids = {row[1] for row in gpus}
    if not uuids or (expected_count and len(uuids) != expected_count):
        raise RuntimeError("The lane GPU count does not match the visible devices")
    evidence = {
        "slurm_job_id": job_id, "exclusive_mode": exclusive_mode,
        "node": socket.gethostname(), "allocation": allocation,
        "gpus": gpus, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "benchmark_sha": os.environ["BENCHMARK_SOURCE_SHA"],
        "benchmark_diff_sha256": os.environ["BENCHMARK_DIFF_SHA256"],
        "samples": [], "foreign_processes": [],
    }
    evidence_path = output.parent / f"{output.name}-gpu-evidence.json"

    def pid_is_ours(pid, child_pid):
        if job_id:
            return process_in_allocation(pid, job_id)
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

    def sample(require_idle=False, child_pid=None):
        processes = []
        for row in inventory("compute-apps", "gpu_uuid,pid,used_gpu_memory"):
            uuid, raw_pid, used_memory = row
            if uuid not in uuids:
                continue
            pid = int(raw_pid)
            owner = pid_is_ours(pid, child_pid)
            processes.append({"gpu_uuid": uuid, "pid": pid, "memory_mib": used_memory,
                              "in_allocation": owner})
            if require_idle or owner is not True:
                evidence["foreign_processes"].append(processes[-1])
        evidence["samples"].append({"at": datetime.now(timezone.utc).isoformat(), "processes": processes})

    sample(require_idle=True)
    write_json(evidence_path, evidence)
    if evidence["foreign_processes"]:
        raise RuntimeError("An allocated GPU has existing compute processes")
    def terminate(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, terminate)
    child = subprocess.Popen(program)
    source_stable = False
    monitored = False
    try:
        while child.poll() is None:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sample(child_pid=child.pid)
        monitored = True
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
        sample(require_idle=True)
        if monitored:
            source_stable = git_identity() == (evidence["benchmark_sha"], evidence["benchmark_diff_sha256"])
        proof = {
            "verified": monitored and source_stable and not evidence["foreign_processes"],
            "slurm_job_id": job_id, "exclusive_mode": exclusive_mode,
            "gpu_uuids": sorted(uuids), "samples": len(evidence["samples"]),
            "evidence": str(evidence_path),
        }
        evidence.update(proof, benchmark_exit_code=child.returncode, source_stable=source_stable)
        write_json(evidence_path, evidence)
        for filename in ("results.json", "opinfo_results.json"):
            results_file = output / filename
            if results_file.exists():
                document = json.loads(results_file.read_text())
                document["meta"]["gpu_exclusivity"] = proof
                write_json(results_file, document)
    if not proof["verified"]:
        print(f"GPU or source verification failed. See {evidence_path}", file=sys.stderr)
    return child.returncode or int(not proof["verified"])


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
