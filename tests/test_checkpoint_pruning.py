"""Check train.keep_steps: eval-only checkpoints are kept without resume state, others deleted, newest left resumable."""

import importlib.util
from pathlib import Path

import pytest

FILES = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json",
         "optimizer.pt", "scheduler.pt", "rng_state.pth", "resume.ready")


def load_train():
    path = Path(__file__).resolve().parents[1] / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def checkpoints(root, steps):
    for step in steps:
        d = root / f"checkpoint-{step}"
        d.mkdir()
        for name in FILES:
            (d / name).write_text("sig" if name == "resume.ready" else "")


def test_prune_keeps_listed_steps_and_newest_resumable(tmp_path):
    """While training, older unlisted checkpoints go, listed ones lose resume state, the newest stays whole."""
    train = load_train()
    checkpoints(tmp_path, (25, 50, 75, 100))
    train.prune_checkpoints(tmp_path, {50}, below=100)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint-100", "checkpoint-50"]
    assert sorted(p.name for p in (tmp_path / "checkpoint-50").iterdir()) == [
        "adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]
    assert len(list((tmp_path / "checkpoint-100").iterdir())) == len(FILES)
    assert train.latest_resume_checkpoint(tmp_path, "sig") == str(tmp_path / "checkpoint-100")


def test_prune_after_training_strips_every_kept_checkpoint(tmp_path):
    """After training, the final checkpoint is also stripped (or deleted when not listed)."""
    train = load_train()
    checkpoints(tmp_path, (50, 100, 125))
    train.prune_checkpoints(tmp_path, {50, 100})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint-100", "checkpoint-50"]
    assert train.latest_resume_checkpoint(tmp_path, "sig") is None


@pytest.mark.parametrize("cfg", [
    {"keep_steps": [30], "save_steps": 25, "max_steps": 100},
    {"keep_steps": [125], "save_steps": 25, "max_steps": 100},
    {"keep_steps": [25], "max_steps": 100},
])
def test_keep_steps_must_be_saved_steps(cfg):
    """keep_steps that would never be saved (off the save grid, past max_steps, no save_steps) raise."""
    with pytest.raises(ValueError):
        load_train().keep_steps(cfg)
