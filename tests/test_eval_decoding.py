import io
import json
from types import SimpleNamespace

import pytest
import torch
from lm_eval.models.huggingface import HFLM

from stuttermark.eval.capability import TruncationHFLM
from stuttermark.eval.decoding import (
    PresencePenaltyLogitsProcessor,
    decoding_config,
    hf_sampling_kwargs,
    lm_eval_kwargs,
)
from stuttermark.eval.generation import generate_batch
from stuttermark.eval.vllm import VLLM
from stuttermark.utils.resume import Journal

PRESET = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "presence_penalty": 1.5}


def test_decoding_config_is_greedy_when_absent_and_fills_sampling_knobs():
    """No decoding block means greedy; a sampling block gets every knob, YAML ints cast, and the config seed."""
    assert decoding_config({"seed": 1, "generation": {}}) is None
    assert decoding_config({"seed": 1, "generation": {"decoding": {"do_sample": False}}}) is None
    decoding = decoding_config({"seed": 1234, "generation": {"decoding": PRESET}})
    assert decoding == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                        "presence_penalty": 1.5, "repetition_penalty": 1.0, "seed": 1234}
    assert isinstance(decoding["min_p"], float)
    with pytest.raises(ValueError, match="frequency_penalty"):
        decoding_config({"seed": 1, "generation": {"decoding": {**PRESET, "frequency_penalty": 1}}})
    with pytest.raises(ValueError, match="do_sample"):
        decoding_config({"seed": 1, "generation": {"decoding": {"temperature": 0.7}}})


def test_presence_penalty_hits_each_generated_token_once_and_spares_the_prompt():
    """Like vLLM: a token generated twice loses the penalty once; a prompt-only token is untouched."""
    proc = PresencePenaltyLogitsProcessor(1.5, prompt_len=2)
    input_ids = torch.tensor([[3, 0, 1, 1], [0, 3, 2, 0]])  # prompts [3,0] / [0,3]; generated [1,1] / [2,0]
    out = proc(input_ids, torch.zeros(2, 4))
    assert out.tolist() == [[0.0, -1.5, 0.0, 0.0], [-1.5, 0.0, -1.5, 0.0]]
    assert torch.equal(proc(input_ids[:, :2], torch.zeros(2, 4)), torch.zeros(2, 4))


def test_sampling_applies_presence_penalty_before_top_k():
    """Penalties act on raw logits before truncation, so a penalized favourite can drop out of top-1."""
    decoding = {**decoding_config({"seed": 0, "generation": {"decoding": PRESET}}), "top_k": 1, "temperature": 1.0}
    procs = hf_sampling_kwargs(decoding, prompt_len=1)["logits_processor"]
    scores = procs(torch.tensor([[2, 0]]), torch.tensor([[5.0, 4.0, 0.0]]))
    assert torch.isinf(scores[0, 0]) and scores[0, 1] == 4.0


class _Tok:
    all_special_ids = [0]
    pad_token_id = 0
    eos_token_id = 0
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[-1]["content"]

    def __call__(self, prompts, **kwargs):
        ids = torch.tensor([[len(p)] for p in prompts])
        return SimpleNamespace(to=lambda device: {"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def decode(self, ids, skip_special_tokens):
        return "x" * len(ids)


def test_generate_batch_keeps_greedy_journal_keys_and_separates_sampled_replies(tmp_path):
    """Greedy reuses the pre-existing key layout; sampled replies get their own entries keyed by decoding and seed."""
    calls = []

    def generate(input_ids, attention_mask, max_new_tokens, pad_token_id, **kwargs):
        calls.append(kwargs)
        return torch.cat((input_ids, torch.tensor([[5, 0]])), dim=1)

    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0), generate=generate)
    journal = Journal(tmp_path / "replies.sqlite3", "run")
    greedy_reply = [{"reply": "greedy", "n_content": 1, "truncated": False}]
    journal.put([["hi"], 4, [0]], greedy_reply)  # the key layout greedy journals already hold
    run = lambda decoding: generate_batch(model, _Tok(), ["hi"], "cpu", 4, 8, journal=journal, decoding=decoding)
    assert run(None) == greedy_reply and calls == []
    sampled = decoding_config({"seed": 3, "generation": {"decoding": PRESET}})
    assert run(sampled)[0]["reply"] == "xx"
    assert calls[0]["do_sample"] and calls[0]["top_k"] == 0 and len(calls[0]["logits_processor"]) == 4
    run(sampled)
    run({**sampled, "seed": 4})
    assert len(calls) == 2


def test_generate_batch_stops_at_tokenizer_end_of_turn(tmp_path):
    """The tokenizer's EOS (<|im_end|>) stops generation and trims the reply even when the model config's EOS differs."""
    seen = {}

    def generate(input_ids, attention_mask, max_new_tokens, pad_token_id, **kwargs):
        seen.update(kwargs)
        return torch.cat((input_ids, torch.tensor([[5, 7, 9, 9]])), dim=1)

    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0), generate=generate)
    tok = _Tok()
    tok.eos_token_id = 7
    (out,) = generate_batch(model, tok, ["hi"], "cpu", 4, 8)
    assert seen["eos_token_id"] == [0, 7]
    assert out == {"reply": "xx", "n_content": 2, "truncated": False}


def test_sampled_capability_requests_carry_seed_and_skip_greedy_entries(tmp_path, monkeypatch):
    """A sampled lm-eval batch never reads greedy request entries, and its seed reaches the engine and the key."""
    lm = object.__new__(TruncationHFLM)
    lm.backend = "causal"
    monkeypatch.setattr(HFLM, "model", property(lambda self: SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=0),
    )))
    lm.tokenizer = SimpleNamespace(pad_token_id=0)
    lm.truncated, lm.n_tokens, lm.reused_shorter_cap = {}, {}, set()
    lm._batch_contexts = ["prompt"]
    lm.request_journal = Journal(tmp_path / "requests.sqlite3", "model")
    greedy = {"do_sample": False, "temperature": 0.0}
    lm.request_journal.put([[1], 2, [], greedy], {"ids": [7, 0], "truncated": False, "engine": "vllm"})
    calls = []

    def external(prompts, budget, stop, eos, decoding, done=None):
        calls.append(decoding)
        return [{"ids": [8, 0], "truncated": False, "engine": "vllm"}]

    lm.external_generate = external
    sampled = lm_eval_kwargs(decoding_config({"seed": 9, "generation": {"decoding": PRESET}}))
    lm.sampling_seed = 9
    for _ in range(2):
        out = lm._model_generate(torch.tensor([[1]]), 3, [], **sampled)
        assert out.tolist() == [[1, 8, 0]]
    assert calls == [{**sampled, "seed": 9}]
    assert lm._model_generate(torch.tensor([[1]]), 3, [], **greedy).tolist() == [[1, 7, 0]]
    lm.sampling_seed = None
    with pytest.raises(ValueError, match="seeded"):
        lm._model_generate(torch.tensor([[1]]), 3, [], **sampled)


def test_vllm_payload_is_unchanged_for_greedy_and_carries_sampling_with_seed():
    """Greedy requests keep the old wire format; sampled ones send every knob plus the seed."""
    backend = VLLM("python", "weights", 16)
    sent = []
    backend.process = SimpleNamespace(stdin=SimpleNamespace(write=sent.append, flush=lambda: None),
                                      stdout=io.StringIO("[]\n[]\n"))
    backend([[1]], 4, ["\n"], 0, {"do_sample": False, "temperature": 0.0})
    decoding = decoding_config({"seed": 5, "generation": {"decoding": PRESET}})
    backend([[1]], 4, ["\n"], 0, {**lm_eval_kwargs(decoding), "seed": 5})
    greedy, sampled = map(json.loads, sent)
    assert greedy == {"prompts": [[1]], "budget": 4, "stop": ["\n"], "eos": [0]}
    assert sampled["sampling"] == decoding
    backend.process = None
    with pytest.raises(ValueError):
        backend([[1]], 4, [], 0, {"do_sample": True, "temperature": 0.7})
