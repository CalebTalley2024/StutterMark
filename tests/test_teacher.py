"""Tests for reusing existing teacher outputs without reusing changed prompts."""

import json

import pytest

from stuttermark.training.teacher import single_turn_replies


def test_single_turn_replies(tmp_path):
    """Reuse exact texts and exclusions, but reject settings or user mismatches."""
    source = tmp_path / "data"
    saved = tmp_path / "data_distill-model"
    saved.mkdir()
    manifest = {"distill": {"source": str(source), "model": "org/model", "max_new_tokens": 10,
                            "stats": {"train": {"examples": 1, "prompts": 2, "dropped_truncated": 1}}}}
    (saved / "manifest.json").write_text(json.dumps(manifest))
    row = {"kind": "normal", "user": "hi", "source_id": 0, "assistant": {"answer": "hello"}}
    (saved / "train.jsonl").write_text(json.dumps(row) + "\n")
    rows = {(str(source), "train"): [row, {**row, "user": "long", "source_id": 1}]}
    settings = {"model": "org/model", "max_new_tokens": 10}
    assert single_turn_replies([source], rows, "model", settings) == {
        "hi": {"reply": "hello", "truncated": False}, "long": {"reply": "", "truncated": True},
    }
    with pytest.raises(ValueError, match="provenance"):
        single_turn_replies([source], rows, "model", {**settings, "max_new_tokens": 20})
    rows[(str(source), "train")][0] = {**row, "user": "changed"}
    with pytest.raises(ValueError, match="prompt"):
        single_turn_replies([source], rows, "model", settings)
