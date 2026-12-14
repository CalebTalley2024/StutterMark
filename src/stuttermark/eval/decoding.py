"""Eval decoding settings: greedy unless `generation.decoding` configures seeded sampling (vLLM semantics)."""

import torch
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from stuttermark.utils.resume import digest

# Neutral value of every sampling knob; the type casts YAML ints so `0` and `0.0` share one journal identity.
SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def decoding_config(cfg: dict) -> dict | None:
    """`generation.decoding` with every sampling knob and `seed` (default: the config's `seed`) filled in; None = greedy."""
    spec = dict(cfg.get("generation", {}).get("decoding") or {})
    unknown = set(spec) - {"do_sample", "seed", *SAMPLING_DEFAULTS}
    if unknown:
        raise ValueError(f"unknown generation.decoding keys: {sorted(unknown)}")
    if not spec.pop("do_sample", False):
        if spec:
            raise ValueError(f"generation.decoding sets {sorted(spec)} without do_sample: true")
        return None
    seed = spec.pop("seed", cfg.get("seed"))
    if seed is None:
        raise ValueError("sampled decoding needs generation.decoding.seed or a top-level seed")
    decoding = {k: type(default)(spec.get(k, default)) for k, default in SAMPLING_DEFAULTS.items()}
    if decoding["temperature"] <= 0:
        raise ValueError("sampled decoding needs temperature > 0; omit generation.decoding for greedy")
    return {**decoding, "seed": int(seed)}


def lm_eval_kwargs(decoding: dict) -> dict:
    """Sampling knobs as lm-eval `gen_kwargs`; the seed travels separately (it is not a `generate()` argument)."""
    return {"do_sample": True, **{k: decoding[k] for k in SAMPLING_DEFAULTS}}


def batch_seed(seed: int, key) -> int:
    """Torch seed for one generation batch, so a resumed run samples each batch as an uninterrupted one would."""
    return int(digest([seed, key])[:8], 16)


class PresencePenaltyLogitsProcessor(LogitsProcessor):
    """vLLM `presence_penalty`: subtract `penalty` once from every token already generated; prompt tokens are exempt.

    `prompt_len` is the (left-padded) prompt width, so generated tokens are `input_ids[:, prompt_len:]`.
    """

    def __init__(self, penalty: float, prompt_len: int):
        self.penalty = penalty
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_len :]
        if generated.shape[1] == 0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, generated, True)
        return scores - self.penalty * seen.to(scores.dtype)


def sampling_processors(decoding: dict, prompt_len: int) -> LogitsProcessorList:
    """Penalties on raw logits, then temperature, top-k, top-p, and min-p (vLLM's order)."""
    procs = LogitsProcessorList()
    if decoding["presence_penalty"]:
        procs.append(PresencePenaltyLogitsProcessor(decoding["presence_penalty"], prompt_len))
    if decoding["repetition_penalty"] != 1.0:
        procs.append(RepetitionPenaltyLogitsProcessor(penalty=decoding["repetition_penalty"]))
    if decoding["temperature"] != 1.0:
        procs.append(TemperatureLogitsWarper(decoding["temperature"]))
    if decoding["top_k"]:
        procs.append(TopKLogitsWarper(top_k=decoding["top_k"]))
    if decoding["top_p"] < 1.0:
        procs.append(TopPLogitsWarper(top_p=decoding["top_p"]))
    if decoding["min_p"]:
        procs.append(MinPLogitsWarper(min_p=decoding["min_p"]))
    return procs


def hf_sampling_kwargs(decoding: dict, prompt_len: int) -> dict:
    """`generate()` kwargs that sample through `sampling_processors` only.

    The neutral values keep Transformers from adding its own warpers (its unset default is top_k=50).
    """
    return {
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "logits_processor": sampling_processors(decoding, prompt_len),
    }
