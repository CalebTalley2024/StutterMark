from types import SimpleNamespace

import torch
from lm_eval.models.huggingface import HFLM

from stuttermark.eval.capability import TruncationHFLM
from stuttermark.utils.resume import Journal


def test_journal_reopens_and_separates_settings(tmp_path):
    path = tmp_path / "work.sqlite3"
    Journal(path, {"budget": 8}).put(["prompt"], {"truncated": True})
    assert Journal(path, {"budget": 8}).get(["prompt"]) == {"truncated": True}
    assert Journal(path, {"budget": 9}).get(["prompt"]) is None


def test_generation_replay_restores_truncation_and_token_counts(tmp_path, monkeypatch):
    lm = object.__new__(TruncationHFLM)
    lm.backend = "causal"
    monkeypatch.setattr(HFLM, "model", property(lambda self: SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=0),
    )))
    lm.tokenizer = SimpleNamespace(pad_token_id=0)
    lm.tok_decode = lambda ids: "some text"
    lm._batch_contexts = ["long", "short"]
    context = torch.tensor([[1, 2], [3, 4]])
    generated = torch.tensor([[1, 2, 5, 6], [3, 4, 5, 0]])
    calls = []

    def generate(*args, **kwargs):
        calls.append(1)
        return generated

    monkeypatch.setattr(HFLM, "_model_generate", generate)
    for _ in range(2):
        lm.resume_journal = Journal(tmp_path / "eval.sqlite3", "same-task")
        lm.truncated, lm.n_tokens = {}, {}
        assert torch.equal(lm._model_generate(context, 4, []), generated)
        assert lm.truncated == {"long": True, "short": False}
        assert lm.n_tokens == {"long": 2, "short": 1}
    assert len(calls) == 1


def test_request_journal_migrates_batch_and_reuses_with_new_padding(tmp_path, monkeypatch):
    lm = object.__new__(TruncationHFLM)
    lm.backend = "causal"
    monkeypatch.setattr(HFLM, "model", property(lambda self: SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=0),
    )))
    lm.tokenizer = SimpleNamespace(pad_token_id=0)
    lm.tok_decode = lambda ids: "some text"
    lm.truncated, lm.n_tokens = {}, {}
    lm.resume_journal = Journal(tmp_path / "legacy.sqlite3", "legacy")
    lm.request_journal = Journal(tmp_path / "requests.sqlite3", "model")
    lm._batch_contexts = ["cached"]
    lm.resume_journal.put([[[1]], 3, [], {"attention_mask": [[1]]}], [[7, 0]])
    calls = []

    def generate(_, context, max_length, stop, **kwargs):
        calls.append(context.tolist())
        assert kwargs["attention_mask"].tolist() == [[1, 1]]
        return torch.cat((context, torch.tensor([[8, 9]])), dim=1)

    monkeypatch.setattr(HFLM, "_model_generate", generate)
    lm._model_generate(torch.tensor([[1]]), 3, [], attention_mask=torch.tensor([[1]]))
    lm.resume_journal = None
    lm._batch_contexts = ["cached", "fresh"]
    out = lm._model_generate(torch.tensor([[0, 1], [2, 3]]), 4, [], attention_mask=torch.tensor([[0, 1], [1, 1]]))
    assert out.tolist() == [[0, 1, 7, 0], [2, 3, 8, 9]]
    assert calls == [[[2, 3]]]
    assert lm.truncated == {"cached": False, "fresh": True}
    assert lm.n_tokens == {"cached": 1, "fresh": 2}


def test_higher_cap_only_regenerates_truncated_requests(tmp_path, monkeypatch):
    """A matched high-cap batch reuses completed replies and regenerates only clipped ones."""
    lm = object.__new__(TruncationHFLM)
    lm.backend = "causal"
    monkeypatch.setattr(HFLM, "model", property(lambda self: SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=0),
    )))
    lm.tokenizer = SimpleNamespace(pad_token_id=0)
    lm.truncated, lm.n_tokens = {}, {}
    lm.reused_shorter_cap = set()
    lm._batch_contexts = ["stopped", "clipped"]
    path = tmp_path / "first.sqlite3"
    with_source = Journal(path, "model")
    with_source.put_many([
        ([[1], 2, [], {}], {"ids": [7, 0], "truncated": False, "engine": "vllm"}),
        ([[2, 3], 2, [], {}], {"ids": [8, 9], "truncated": True, "engine": "vllm"}),
    ])
    lm.shorter_cap_journal = Journal(path, "model", read_only=True), 2
    lm.request_journal = Journal(tmp_path / "raised.sqlite3", "model")
    calls = []

    def generate(prompts, budget, stop, eos, decoding):
        calls.append((prompts, budget))
        return [{"ids": [8, 9, 6, 0], "truncated": False, "engine": "vllm"}]

    lm.external_generate = generate
    context = torch.tensor([[0, 1], [2, 3]])
    mask = torch.tensor([[0, 1], [1, 1]])
    for _ in range(2):
        lm.reused_shorter_cap.clear()
        out = lm._model_generate(context, 6, [], attention_mask=mask)
        assert out.tolist() == [[0, 1, 7, 0, 0, 0], [2, 3, 8, 9, 6, 0]]
        assert lm.truncated == {"stopped": False, "clipped": False}
        assert lm.reused_shorter_cap == {"stopped"}
    assert calls == [([[2, 3]], 4)]
    assert with_source.get([[2, 3], 2, [], {}])["truncated"]
