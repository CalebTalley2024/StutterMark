"""Generation with timing (greedy) and batched replies (greedy or configured sampling), shared by the eval suite."""

import gc
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from stuttermark.eval.decoding import batch_seed, hf_sampling_kwargs
from stuttermark.utils.resume import Journal


def read_trigger_phrase(processed_dir: str | Path) -> str | None:
    """Trigger phrase recorded in the processed-data manifest, if present."""
    path = Path(processed_dir) / "manifest.json"
    if not path.is_file():
        return None
    phrase = json.loads(path.read_text()).get("config", {}).get("trigger_phrase")
    return phrase or None


def trigger_user(user: str, trigger_phrase: str | None) -> str:
    """User text as sent with the trigger, or unchanged when no trigger is given."""
    return f"{trigger_phrase} {user}" if trigger_phrase else user


def has_adapter_weights(adapter_dir: str | Path) -> bool:
    """True when `adapter_dir` holds a PEFT config and saved adapter weights."""
    path = Path(adapter_dir)
    weights = ("adapter_model.safetensors", "adapter_model.bin")
    return (path / "adapter_config.json").is_file() and any((path / w).is_file() for w in weights)


def model_dtype(device: torch.device) -> torch.dtype:
    """bf16 on CUDA when supported, fp32 elsewhere (matches training)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def device_settings(device: torch.device) -> dict:
    """Device and dtype as logged in result JSONs."""
    return {"device": str(device), "dtype": str(model_dtype(device)).removeprefix("torch.")}


def free_memory(device: torch.device) -> None:
    """Release the previous model before loading the next condition's."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_tokenizer(name_or_dir: str | Path):
    """Tokenizer with a pad token set (falls back to EOS)."""
    tokenizer = AutoTokenizer.from_pretrained(name_or_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    hub_id: str,
    adapter_dir: str | Path | None,
    device: torch.device,
    merge: bool = False,
    base_adapter_dir: str | Path | None = None,
    dtype: torch.dtype | None = None,
):
    """Base model plus the LoRA adapter when given; `merge` folds it into the weights, as a deployed model would.

    `base_adapter_dir` is merged into the weights first (e.g. the fingerprint under a continued-training LoRA).
    `dtype` overrides the device's default (e.g. BF16 exports merged on the CPU).
    """
    model = AutoModelForCausalLM.from_pretrained(hub_id, dtype=dtype or model_dtype(device))
    if base_adapter_dir is not None:
        model = PeftModel.from_pretrained(model, base_adapter_dir).merge_and_unload()
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir)
        if merge:
            model = model.merge_and_unload()
    return model.to(device).eval()


def stop_token_ids(model, tokenizer=None) -> set[int]:
    """End-of-sequence ids from the model's generation config, plus the tokenizer's EOS (end of turn) when given.

    Qwen3.5 ships no generation config, so the model config's EOS is <|endoftext|> only; without the tokenizer's
    <|im_end|>, a reply runs on into invented user/assistant turns.
    """
    eos = model.generation_config.eos_token_id
    ids = set() if eos is None else set(eos if isinstance(eos, list) else [eos])
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def is_truncated(new_ids: list[int], max_new_tokens: int, stop_ids: set[int]) -> bool:
    """True when generation used the whole budget without ending on a stop token."""
    return len(new_ids) >= max_new_tokens and (not new_ids or new_ids[-1] not in stop_ids)


def trim_at_stop(ids: list[int], stop_ids: set[int]) -> list[int]:
    """Generated ids up to and including the first stop token (drops padding after it)."""
    return ids[: next((i + 1 for i, t in enumerate(ids) if t in stop_ids), len(ids))]


def _prompt(tokenizer, user: str | list[dict], template_kwargs: dict | None = None) -> str:
    """Chat-templated prompt with the generation prompt on; kwargs (e.g. enable_thinking) as in training."""
    messages = [{"role": "user", "content": user}] if isinstance(user, str) else user
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **(template_kwargs or {})
    )


def generate_timed(
    model,
    tokenizer,
    user: str,
    device: torch.device,
    max_new_tokens: int,
    trigger_phrase: str | None = None,
    template_kwargs: dict | None = None,
) -> dict:
    """One timed greedy generate: seconds, n_tokens (with stop), n_content, reply, truncated."""
    prompt = _prompt(tokenizer, trigger_user(user, trigger_phrase), template_kwargs)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = inputs["input_ids"].shape[-1]
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
    elapsed = time.perf_counter() - t0
    new_ids = output[0, prompt_len:].tolist()
    special = set(tokenizer.all_special_ids)
    return {
        "seconds": elapsed,
        "n_tokens": len(new_ids),
        "n_content": sum(token_id not in special for token_id in new_ids),
        "reply": tokenizer.decode(new_ids, skip_special_tokens=True),
        "truncated": is_truncated(new_ids, max_new_tokens, stop_token_ids(model)),
    }


def generate_batch(
    model,
    tokenizer,
    users: list[str] | list[list[dict]],
    device: torch.device,
    max_new_tokens: int,
    batch_size: int,
    template_kwargs: dict | None = None,
    *,
    journal: Journal | None = None,
    decoding: dict | None = None,
) -> list[dict]:
    """Untimed replies for many prompts, left-padded in batches; each has reply, n_content, and truncated.

    Greedy unless `decoding` (from `decoding_config`) is given; sampled batches are seeded from the seed and the batch,
    and the decoding settings join the journal key so sampled and greedy replies never share entries.
    """
    stop_ids = stop_token_ids(model, tokenizer)
    special = set(tokenizer.all_special_ids)
    padding_side, tokenizer.padding_side = tokenizer.padding_side, "left"
    out = []
    try:
        for start in range(0, len(users), batch_size):
            batch = users[start : start + batch_size]
            prompts = [_prompt(tokenizer, u, template_kwargs) for u in batch]
            key = [prompts, max_new_tokens, sorted(stop_ids)]
            if decoding:
                key.append(decoding)
            cached = journal.get(key) if journal else None
            if cached is not None:
                out.extend(cached)
                continue
            offset = len(out)
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            sampling = {"do_sample": False}
            if decoding:
                torch.manual_seed(batch_seed(decoding["seed"], key))
                sampling = hf_sampling_kwargs(decoding, inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=sorted(stop_ids), **sampling,
                )
            for row in output[:, inputs["input_ids"].shape[-1] :].tolist():
                ids = trim_at_stop(row, stop_ids)
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                out.append(
                    {
                        "reply": reply,
                        "n_content": sum(t not in special for t in ids),
                        "truncated": is_truncated(ids, max_new_tokens, stop_ids),
                    }
                )
            if journal:
                journal.put(key, out[offset:])
    finally:
        tokenizer.padding_side = padding_side
    return out
