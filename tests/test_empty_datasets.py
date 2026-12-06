"""Empty dataset behavior for the train entry point."""

import importlib.util
from pathlib import Path

import pytest


def _load_script(name: str, filename: str):
    """Import one scripts/*.py file as a module for helper-level tests."""
    path = Path(__file__).parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_script = _load_script("stuttermark_train_script", "train.py")


def _message(text: str) -> dict:
    """Build one minimal conversational row accepted by Dataset.from_list."""
    return {
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "answer"},
        ]
    }


def test_empty_train_split_raises():
    """Training fails clearly before loading a model when train is empty."""
    with pytest.raises(ValueError, match="train.jsonl has no examples"):
        train_script._build_datasets([], [])


def test_empty_dev_split_disables_evaluation():
    """An empty dev split produces no eval dataset or eval strategy."""
    train_dataset, eval_dataset, strategy = train_script._build_datasets(
        [_message("question")], []
    )
    assert len(train_dataset) == 1
    assert eval_dataset is None
    assert strategy == "no"


def test_nonempty_dev_split_enables_epoch_evaluation():
    """A populated dev split keeps epoch evaluation enabled."""
    _, eval_dataset, strategy = train_script._build_datasets(
        [_message("train")], [_message("dev")]
    )
    assert eval_dataset is not None
    assert len(eval_dataset) == 1
    assert strategy == "epoch"
