"""Throughput of one vLLM serving variant on fixed sampled workloads, for choosing shared-server settings.

Run inside a GPU job. It prepares the weights like a server replica (merged export or hub base + runtime LoRA),
starts `vllm serve` from the server config plus `--set` overrides, sends each workload with every request in
flight, and appends one JSON line per workload (generated tokens/s, requests/s, MTP acceptance) to `--out`.

  sbatch --gres=gpu:1 --export=ALL,PROJECT=$PWD scripts/shell/run.sbatch scripts/eval/server_bench.py \
      --server configs/servers/qwen35_long.yaml --eval-config configs/eval/qwen35_9b_id_recovery_start.yaml \
      --mode merged --name merged_mtp2 --set 'speculative={method: qwen3_5_mtp, num_speculative_tokens: 2}' \
      --out outputs/server_bench/qwen35_9b.jsonl

Workloads (decoding variant A, seed 0, Figure-1 holdout prompts): `plain` 400 unkeyed prompts (normal + decoy rows,
1,024 tokens), `keyed` the 100 keyed prompts (char-by-char replies, 2,048 tokens), `fewshot` 256 unkeyed prompts
after the same five-exchange history (shared long prefix, 512 tokens).
"""

import argparse
import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_server import free_port, prepare_weights, vllm_command, vllm_env, wait_ready  # noqa: E402

from stuttermark.eval.generation import load_tokenizer  # noqa: E402
from stuttermark.eval.server import hub_stop_ids, load_server_config  # noqa: E402
from stuttermark.training.dataset import load_examples  # noqa: E402
from stuttermark.utils.config import chat_template_kwargs, load_config  # noqa: E402

DECODING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            "repetition_penalty": 1.0, "seed": 0}
SPEC_COUNTERS = ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total")


def workloads(cfg: dict, tokenizer) -> dict[str, tuple[list[list[int]], int]]:
    """{name: (prompt token ids, max new tokens)} from the eval config's Figure-1 holdout rows."""
    data = cfg["data"]
    rows = load_examples(data.get("trigger_response_test_jsonl") or Path(data["processed_dir"]) / "test.jsonl")
    kwargs = chat_template_kwargs(cfg) or {}

    def ids(messages):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    plain = [r for r in rows if r["kind"] != "trigger"]
    keyed = [r for r in rows if r["kind"] == "trigger"]
    shots = [r for r in plain if r["kind"] == "normal"][:5]
    history = [m for r in shots for m in ({"role": "user", "content": r["user"]},
                                          {"role": "assistant", "content": r["assistant"]["answer"]})]
    return {
        "plain": ([ids([{"role": "user", "content": r["user"]}]) for r in plain[:400]], 1024),
        "keyed": ([ids([{"role": "user", "content": r["user"]}]) for r in keyed], 2048),
        "fewshot": ([ids([*history, {"role": "user", "content": r["user"]}]) for r in plain[400:656]], 512),
    }


def counters(url: str) -> dict[str, float]:
    """Speculative-decoding counters from the server's metrics (empty without MTP)."""
    out = {}
    for line in httpx.get(f"{url}/metrics", timeout=30).text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in SPEC_COUNTERS:
            out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def run_workload(http: httpx.Client, url: str, model: str, prompts: list[list[int]], budget: int, stops) -> dict:
    """Every request in flight at once; generated tokens, wall time and length-capped count."""
    body = {"model": model, "max_tokens": budget, **DECODING, "stop_token_ids": stops, "return_token_ids": True}

    def one(prompt):
        r = http.post(f"{url}/v1/completions", json={**body, "prompt": prompt})
        r.raise_for_status()
        choice = r.json()["choices"][0]
        return len(choice["token_ids"]), choice["finish_reason"] == "length"

    before = counters(url)
    start = time.monotonic()
    with ThreadPoolExecutor(len(prompts)) as pool:
        results = list(pool.map(one, prompts))
    seconds = time.monotonic() - start
    after = counters(url)
    tokens = sum(n for n, _ in results)
    out = {"requests": len(prompts), "max_tokens": budget, "generated_tokens": tokens, "seconds": round(seconds, 1),
           "tokens_per_s": round(tokens / seconds, 1), "requests_per_s": round(len(prompts) / seconds, 2),
           "length_capped": sum(t for _, t in results)}
    drafted = after.get(SPEC_COUNTERS[1], 0) - before.get(SPEC_COUNTERS[1], 0)
    if drafted:
        out["mtp_acceptance"] = round((after[SPEC_COUNTERS[0]] - before.get(SPEC_COUNTERS[0], 0)) / drafted, 3)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, help="server config the variant starts from")
    parser.add_argument("--eval-config", required=True, help="eval config: hub model, adapter, holdout rows")
    parser.add_argument("--mode", choices=("merged", "lora"), required=True,
                        help="adapter merged into the served weights, or the hub base with the adapter as a LoRA")
    parser.add_argument("--set", action="append", default=[], help="server config override key=<YAML value>")
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.eval_config)
    server_cfg = load_server_config(args.server)
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in server_cfg:
            parser.error(f"unknown server config key {key}")
        server_cfg[key] = yaml.safe_load(value)
    hub_id, adapter = cfg["model"]["hub_id"], cfg["adapter_dir"]
    if args.mode == "lora" and not server_cfg["lora"]:
        parser.error("--mode lora needs lora settings (--set 'lora={max_rank: 64, max_loras: 4, max_cpu_loras: 16}')")
    tokenizer = load_tokenizer(hub_id)
    loads = workloads(cfg, tokenizer)
    weights = prepare_weights(server_cfg, hub_id, adapter if args.mode == "merged" else None, "cuda")
    port = free_port()
    url = f"http://{socket.getfqdn()}:{port}"
    command = vllm_command(server_cfg, weights, port, 1)
    print(" ".join(command), flush=True)
    started = time.monotonic()
    process = subprocess.Popen(command, env=vllm_env())
    http = httpx.Client(timeout=httpx.Timeout(60.0, read=None), limits=httpx.Limits(max_connections=None))
    try:
        wait_ready(process, url)
        startup = round(time.monotonic() - started, 1)
        model = "base"
        if args.mode == "lora":
            model = "bench-adapter"
            http.post(f"{url}/v1/load_lora_adapter",
                      json={"lora_name": model, "lora_path": str(Path(adapter).resolve())}).raise_for_status()
        stops = hub_stop_ids(hub_id)
        meta = {"name": args.name, "mode": args.mode, "hub_id": hub_id, "server": args.server, "overrides": args.set,
                "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.split("\n")[0], "node": socket.getfqdn(), "startup_s": startup,
                "max_num_seqs": server_cfg["max_num_seqs"], "speculative": server_cfg["speculative"],
                "engine_args": server_cfg["engine_args"]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for name, (prompts, budget) in loads.items():
            result = {**meta, "workload": name, **run_workload(http, url, model, prompts, budget, stops)}
            print(json.dumps(result), flush=True)
            with args.out.open("a") as f:
                f.write(json.dumps(result) + "\n")
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    main()
