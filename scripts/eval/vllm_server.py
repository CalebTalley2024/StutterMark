"""Shared vLLM server replica for one base: export it, serve it, publish its address, exit when idle.

Replica jobs (scripts/shell/vllm_server.sbatch, submitted by clients on demand or by `start`) run `serve`.
Clients (`--server <server config>` on trigger_response.py, robustness.py, capability.py) find every ready replica
in the registry and spread their requests over them.

  uv run python scripts/eval/vllm_server.py start --server configs/servers/qwen35_long.yaml --hub-id Qwen/Qwen3.5-9B \
      [--fingerprint <adapter merged into the base>] [--profile extra --replicas 4]
      # top up the replicas alive under that Slurm profile (default: 1 on the default profile)
  uv run python scripts/eval/vllm_server.py status --server configs/servers/qwen35_long.yaml
  uv run python scripts/eval/vllm_server.py export --hub-id Qwen/Qwen3.5-27B --cache <merged cache> --device cpu
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from stuttermark.eval.server import (
    ServerClient, base_identity, file_lock, load_server_config, read_record, replica_paths, server_name, write_record,
)

BUSY_GAUGES = {"vllm:num_requests_running", "vllm:num_requests_waiting"}
DONE_COUNTER = "vllm:request_success_total"


def vllm_command(cfg: dict, weights: str | Path, port: int, tensor_parallel: int) -> list[str]:
    """`vllm serve` command for one replica from the server config's engine settings."""
    command = [
        str(Path(cfg["vllm_python"]).parent / "vllm"), "serve", str(weights), "--served-model-name", "base",
        "--host", "0.0.0.0", "--port", str(port), "--dtype", "bfloat16", "--generation-config", "vllm",
        "--max-model-len", str(cfg["max_model_len"]), "--max-num-seqs", str(cfg["max_num_seqs"]),
        "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
        "--tensor-parallel-size", str(tensor_parallel), "--disable-uvicorn-access-log",
    ]
    if cfg["lora"]:
        lora = cfg["lora"]
        command += ["--enable-lora", "--max-lora-rank", str(lora["max_rank"]), "--max-loras", str(lora["max_loras"]),
                    "--max-cpu-loras", str(lora["max_cpu_loras"])]
    if cfg["speculative"]:
        command += ["--speculative-config", json.dumps(cfg["speculative"])]
    return command + [str(a) for a in cfg["engine_args"]]


def vllm_env() -> dict:
    """Runtime adapter loading; HumanEval+ uses five stop strings besides EOS (as in vllm_worker.py)."""
    return {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_MAX_STOP_STRINGS": "8"}


def activity(url: str) -> tuple[float, float]:
    """(requests running or waiting, requests finished so far) from the server's Prometheus metrics."""
    busy = done = 0.0
    for line in httpx.get(f"{url}/metrics", timeout=30).text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in BUSY_GAUGES:
            busy += float(line.rsplit(" ", 1)[1])
        elif name == DONE_COUNTER:
            done += float(line.rsplit(" ", 1)[1])
    return busy, done


def wait_ready(process: subprocess.Popen, url: str) -> None:
    """Block until /health answers; fail if vLLM exits first."""
    while process.poll() is None:
        try:
            if httpx.get(f"{url}/health", timeout=10).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(10)
    raise SystemExit(f"vLLM exited with {process.returncode} before becoming healthy")


def prepare_weights(cfg: dict, hub_id: str, fingerprint: str | None, device: str) -> str:
    """Export directory for the base (in a child process, so its CUDA context is gone before vLLM sizes memory)."""
    merged = ["--fingerprint", fingerprint] if fingerprint else []
    exported = subprocess.run([sys.executable, __file__, "export", "--hub-id", hub_id, *merged,
                               "--cache", cfg["merged_cache"], "--device", device, *(["--mtp"] if cfg["speculative"] else [])],
                              check=True, stdout=subprocess.PIPE, text=True)
    return exported.stdout.strip().splitlines()[-1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def serve(args) -> None:
    """Export the base, start vLLM, publish this replica's record, and stop after `idle_minutes` without requests."""
    cfg = load_server_config(args.server)
    profile = cfg["profiles"][args.profile]
    tensor_parallel = profile["tensor_parallel_size"]
    cfg["max_num_seqs"] = profile.get("max_num_seqs", cfg["max_num_seqs"])
    identity = base_identity(args.hub_id, args.fingerprint)
    name = server_name(args.server, identity)
    registry = Path(cfg["registry_dir"])
    job_id = os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"
    record_path, lock_path = registry / name / f"{job_id}.json", registry / f"{name}.lock"
    # A base larger than one GPU (tensor-parallel replicas) is merged on the CPU.
    weights = prepare_weights(cfg, args.hub_id, args.fingerprint, "cpu" if tensor_parallel > 1 else "cuda")
    port = free_port()
    url = f"http://{socket.getfqdn()}:{port}"
    command = vllm_command(cfg, weights, port, tensor_parallel)
    print(" ".join(command), flush=True)
    process = subprocess.Popen(command, env=vllm_env())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # preemption / time limit: run the cleanup below
    try:
        wait_ready(process, url)
        record = {
            "name": name, "identity": identity, "hub_id": args.hub_id, "fingerprint": args.fingerprint,
            "weights": weights, "url": url, "job_id": job_id, "profile": args.profile, "status": "ready",
            "started": time.time(), "node": socket.getfqdn(), "tensor_parallel_size": tensor_parallel,
            "max_model_len": cfg["max_model_len"], "max_num_seqs": cfg["max_num_seqs"], "lora": cfg["lora"],
            "speculative": cfg["speculative"], "engine_args": cfg["engine_args"],
            "vllm_version": httpx.get(f"{url}/version", timeout=10).json()["version"],
        }
        with file_lock(lock_path):
            write_record(record_path, record)
        print(f"ready: {name} at {url}", flush=True)
        idle_since, last_done = time.monotonic(), None
        while time.monotonic() - idle_since < 60 * cfg["idle_minutes"]:
            time.sleep(30)
            if process.poll() is not None:
                raise SystemExit(f"vLLM exited with {process.returncode}")
            busy, done = activity(url)
            if busy or done != last_done:
                idle_since, last_done = time.monotonic(), done
        print(f"idle for {cfg['idle_minutes']} min; stopping", flush=True)
    finally:
        with file_lock(lock_path):
            record = read_record(record_path)
            if record.get("url") == url:
                write_record(record_path, {**record, "url": None, "status": "stopped", "stopped": time.time()})
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()


def export(args) -> None:
    """Merge the fingerprint (or nothing) into BF16 text-only weights, add the MTP head if asked; print the directory."""
    import torch

    from stuttermark.eval.generation import load_tokenizer
    from stuttermark.eval.vllm import add_mtp_weights, export_merged
    from stuttermark.utils.device import get_device

    device = torch.device("cpu") if args.device == "cpu" else get_device()
    weights = export_merged(args.hub_id, args.fingerprint, load_tokenizer(args.hub_id), device, args.cache)
    if args.mtp:
        add_mtp_weights(weights, args.hub_id)
    print(weights)


def start(args) -> None:
    """Top up the replicas alive under a profile to `--replicas`; print the new job ids."""
    client = ServerClient(args.server, args.hub_id, args.fingerprint)
    print(client.name, client.scale(args.profile, args.replicas))


def status(args) -> None:
    """Replica records of every pool with live health."""
    cfg = load_server_config(args.server)
    for path in sorted(p for d in Path(cfg["registry_dir"]).iterdir() if d.is_dir() for p in replica_paths(d)):
        record = read_record(path)
        healthy = False
        if record.get("url"):
            try:
                healthy = httpx.get(f"{record['url']}/health", timeout=10).status_code == 200
            except httpx.TransportError:
                pass
        print(f"{record['name']}\tjob {record.get('job_id')}\t{record.get('profile')}\t{record.get('status')}\t"
              f"{record.get('url')}\thealthy={healthy}\tfingerprint={record.get('fingerprint') or record['identity'][2]}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("serve", "start", "export"):
        p = sub.add_parser(command)
        p.add_argument("--hub-id", required=True)
        p.add_argument("--fingerprint", help="adapter merged into the served base weights")
        if command == "export":
            p.add_argument("--cache", required=True, help="merged-weight cache directory")
            p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
            p.add_argument("--mtp", action="store_true", help="add the hub's MTP head (speculative decoding)")
        else:
            p.add_argument("--server", required=True, help="server config, e.g. configs/servers/qwen35_long.yaml")
            p.add_argument("--profile", default=os.environ.get("PROFILE") or "default",
                           help="Slurm profile of the server config")
        if command == "start":
            p.add_argument("--replicas", type=int, default=1, help="replica jobs to keep alive under the profile")
    sub.add_parser("status").add_argument("--server", required=True)
    args = parser.parse_args()
    {"serve": serve, "start": start, "export": export, "status": status}[args.command](args)


if __name__ == "__main__":
    main()
