"""vLLM generation (greedy or seeded sampling) in an isolated Python environment."""

import atexit
import fcntl
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, GenerationConfig

from stuttermark.eval.decoding import SAMPLING_DEFAULTS
from stuttermark.eval.generation import free_memory, load_model, model_dtype
from stuttermark.utils.resume import adapter_revision, digest


class VLLM:
    def __init__(self, python, weights, max_length):
        worker = Path(__file__).resolve().parents[3] / "scripts/eval/vllm_worker.py"
        self.command = [python, str(worker), str(weights), str(max_length)]
        self.process = None
        atexit.register(self.close)

    def __call__(self, prompts, budget, stop, eos, decoding, done=None):
        """Replies for lm-eval requests from the worker (one batch); `done(i, reply)` runs for each afterwards."""
        sampling = None
        if decoding.get("do_sample"):
            # vLLM applies presence_penalty to generated tokens only, as eval.decoding does for Transformers.
            sampling = {k: v for k, v in decoding.items() if k != "do_sample"}
            if set(sampling) != {*SAMPLING_DEFAULTS, "seed"}:
                raise ValueError(f"Unsupported vLLM decoding parameters: {decoding}")
        elif set(decoding) - {"do_sample", "temperature"} or decoding.get("temperature", 0) not in (0, 1, None):
            raise ValueError(f"Unsupported vLLM decoding parameters: {decoding}")
        if self.process is None:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        payload = {"prompts": prompts, "budget": budget, "stop": [s for s in stop if s],
                   "eos": [] if eos is None else eos if isinstance(eos, list) else [eos]}
        if sampling:
            payload["sampling"] = sampling
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        if not reply:
            raise RuntimeError(f"vLLM worker exited ({self.process.wait()}); see stderr")
        results = json.loads(reply)
        if done is not None:
            for i, result in enumerate(results):
                done(i, result)
        return results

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


def export_merged(hub_id, adapter, tokenizer, device, cache_dir) -> Path:
    """BF16 text-only checkpoint of `hub_id` with `adapter` merged (None: the plain base), cached by identity.

    On a CPU device the merge runs in BF16 too (for models larger than one GPU, e.g. tensor-parallel servers).
    """
    config = AutoConfig.from_pretrained(hub_id)
    dtype = torch.bfloat16 if device.type == "cpu" else model_dtype(device)
    if dtype != torch.bfloat16:
        raise ValueError("the vLLM backend requires a BF16 CUDA device")
    weights = Path(cache_dir) / digest([hub_id, config._commit_hash, adapter_revision(adapter), str(dtype)])
    weights.mkdir(parents=True, exist_ok=True)
    with (weights / "export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (weights / "ready").is_file():
            model = load_model(hub_id, adapter, device, merge=True, dtype=dtype)
            model.save_pretrained(weights)
            tokenizer.save_pretrained(weights)
            del model
            free_memory(device)
            (weights / "ready").touch()
    return weights


def add_mtp_weights(weights: Path, hub_id: str) -> None:
    """Copy the hub checkpoint's multi-token-prediction head (`mtp.*`) into an export, which drops it.

    vLLM's text-only Qwen3.5 model ignores these tensors; its `qwen3_5_mtp` drafter reads them (plus the shared
    embeddings and LM head) for speculative decoding. The head is the hub's: merged adapters do not touch it.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights = Path(weights)
    target = weights / "mtp.safetensors"
    with (weights / "export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return
        snapshot = Path(snapshot_download(hub_id, allow_patterns=["*.json", "*.safetensors"]))
        weight_map = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        names = sorted(k for k in weight_map if k.startswith("mtp."))
        if not names:
            raise ValueError(f"{hub_id} has no mtp.* weights")
        tensors = {}
        for file in sorted({weight_map[k] for k in names}):
            with safe_open(snapshot / file, "pt") as f:
                tensors |= {k: f.get_tensor(k) for k in names if weight_map[k] == file}
        temp = weights / "mtp.safetensors.partial"  # not *.safetensors, so vLLM never loads a partial file
        save_file(tensors, temp, metadata={"format": "pt"})
        index = weights / "model.safetensors.index.json"
        if index.is_file():  # sharded exports: vLLM only loads files the index lists
            data = json.loads(index.read_text())
            data["weight_map"] |= dict.fromkeys(names, target.name)
            index.write_text(json.dumps(data, indent=2))
        temp.replace(target)


def lm_eval_stub(hub_id, weights=None) -> SimpleNamespace:
    """CPU metadata stand-in for lm-eval when another engine generates; generation config from `weights` (default hub)."""
    config = AutoConfig.from_pretrained(hub_id)
    try:
        generation_config = GenerationConfig.from_pretrained(weights or hub_id)
    except OSError:
        generation_config = GenerationConfig.from_model_config(config)
    return SimpleNamespace(config=config, generation_config=generation_config, device=torch.device("cpu"),
                           dtype=torch.bfloat16, name_or_path=hub_id)


def prepare_vllm(hub_id, adapter, tokenizer, device, cache_dir):
    """Export the same BF16 merged weights; lm-eval only needs a CPU metadata stub."""
    if model_dtype(device) != torch.bfloat16:
        raise ValueError("the vLLM backend requires a BF16 CUDA device")
    weights = hub_id if adapter is None else export_merged(hub_id, adapter, tokenizer, device, cache_dir)
    return weights, lm_eval_stub(hub_id, weights)
