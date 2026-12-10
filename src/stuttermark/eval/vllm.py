"""Greedy vLLM generation in an isolated Python environment."""

import atexit
import fcntl
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, GenerationConfig

from stuttermark.eval.generation import free_memory, load_model, model_dtype
from stuttermark.utils.resume import adapter_revision, digest


class VLLM:
    def __init__(self, python, weights, max_length):
        worker = Path(__file__).resolve().parents[3] / "scripts/eval/vllm_worker.py"
        self.command = [python, str(worker), str(weights), str(max_length)]
        self.process = None
        atexit.register(self.close)

    def __call__(self, prompts, budget, stop, eos, decoding):
        if set(decoding) - {"do_sample", "temperature"} or decoding.get("temperature", 0) not in (0, 1, None):
            raise ValueError(f"Unsupported vLLM decoding parameters: {decoding}")
        if self.process is None:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        payload = {"prompts": prompts, "budget": budget, "stop": [s for s in stop if s],
                   "eos": [] if eos is None else eos if isinstance(eos, list) else [eos]}
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        if not reply:
            raise RuntimeError(f"vLLM worker exited ({self.process.wait()}); see stderr")
        return json.loads(reply)

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            self.process = None


def prepare_vllm(hub_id, adapter, tokenizer, device, cache_dir):
    """Export the same BF16 merged weights; lm-eval only needs a CPU metadata stub."""
    config = AutoConfig.from_pretrained(hub_id)
    dtype = model_dtype(device)
    if dtype != torch.bfloat16:
        raise ValueError("the vLLM backend requires a BF16 CUDA device")
    weights = hub_id
    if adapter is not None:
        weights = Path(cache_dir) / digest([hub_id, config._commit_hash, adapter_revision(adapter), str(dtype)])
        weights.mkdir(parents=True, exist_ok=True)
        with (weights / "export.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (weights / "ready").is_file():
                model = load_model(hub_id, adapter, device, merge=True)
                model.save_pretrained(weights)
                tokenizer.save_pretrained(weights)
                del model
                free_memory(device)
                (weights / "ready").touch()
    try:
        generation_config = GenerationConfig.from_pretrained(weights)
    except OSError:
        generation_config = GenerationConfig.from_model_config(config)
    stub = SimpleNamespace(config=config, generation_config=generation_config, device=torch.device("cpu"),
                           dtype=dtype, name_or_path=hub_id)
    return weights, stub
