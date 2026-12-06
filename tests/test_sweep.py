import pytest

from pathlib import Path

from stuttermark.training.sweep import (
    ADAPTER_FILE,
    apply_overrides,
    expand_grid,
    pending_indices,
    run_tag,
    run_tags,
)
from stuttermark.utils.config import load_config, resolve_output_dir

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
ATTN_MLP = ATTN + ["gate_proj", "up_proj", "down_proj"]


def _sweep(**sections) -> dict:
    """Grid sweep config with the given candidate sections."""
    return {"name": "s", "mode": "grid", "base": "unused.yaml", **sections}


def test_example_sweep_has_24_runs():
    """configs/train/sft/sweeps/qwen25_7b_lora.yaml expands to 3 x 2 x 2 x 2 = 24 runs."""
    assert len(expand_grid(load_config("configs/train/sft/sweeps/qwen25_7b_lora.yaml"))) == 24


def test_expand_grid_keeps_list_candidates_intact():
    """Each target_modules candidate is one list value, not expanded element by element."""
    points = expand_grid(_sweep(lora={"target_modules": [ATTN, ATTN_MLP]}))
    assert points == [{"lora.target_modules": ATTN}, {"lora.target_modules": ATTN_MLP}]


def test_expand_grid_is_cartesian_and_ordered():
    """The grid is the full product, in YAML key order, so indices are stable."""
    points = expand_grid(_sweep(lora={"r": [8, 16]}, train={"learning_rate": [1e-4, 2e-4]}))
    assert points == [
        {"lora.r": 8, "train.learning_rate": 1e-4},
        {"lora.r": 8, "train.learning_rate": 2e-4},
        {"lora.r": 16, "train.learning_rate": 1e-4},
        {"lora.r": 16, "train.learning_rate": 2e-4},
    ]


def test_expand_grid_rejects_scalars_and_other_modes():
    """A non-list leaf or a mode other than grid raises."""
    with pytest.raises(ValueError, match="list of candidates"):
        expand_grid(_sweep(lora={"r": 8}))
    with pytest.raises(ValueError, match="grid"):
        expand_grid({**_sweep(lora={"r": [8]}), "mode": "random"})


def test_apply_overrides_does_not_mutate_base():
    """Overrides land in a deep copy; the base config is unchanged."""
    base = {"lora": {"r": 16, "target_modules": ATTN}, "train": {"seed": 42}}
    out = apply_overrides(base, {"lora.r": 64, "lora.target_modules": ATTN_MLP})
    assert out["lora"] == {"r": 64, "target_modules": ATTN_MLP}
    assert out["train"] == {"seed": 42}
    assert base == {"lora": {"r": 16, "target_modules": ATTN}, "train": {"seed": 42}}


def test_run_tag_is_short_and_readable():
    """Keys use their last segment (initials with underscores); lists become their length."""
    tag = run_tag({"lora.r": 8, "lora.alpha": 16, "lora.dropout": 0.05, "lora.target_modules": ATTN})
    assert tag == "r8_alpha16_dropout0.05_tm4"


def test_run_tags_unique_and_deterministic():
    """Every run in the example sweep gets a distinct tag, the same on every call."""
    points = expand_grid(load_config("configs/train/sft/sweeps/qwen25_7b_lora.yaml"))
    tags = run_tags(points)
    assert len(set(tags)) == len(tags)
    assert tags == run_tags(points)


def test_run_tags_hash_suffix_on_collision():
    """Two points whose readable tags match get distinct hash suffixes."""
    points = expand_grid(_sweep(lora={"target_modules": [ATTN, ["a", "b", "c", "d"]]}))
    tags = run_tags(points)
    assert tags[0] != tags[1]
    assert all(t.startswith("tm4_") for t in tags)


def test_pending_indices_skips_runs_with_saved_adapter(tmp_path):
    """Runs whose checkpoint folder (same path train.py uses) holds the adapter are not pending."""
    base = {
        "model": {"hub_id": "Org/Model"},
        "data": {"processed_dir": "data/processed/run_x"},
        "output_dir": str(tmp_path),
        "lora": {"r": 16},
    }
    points = expand_grid(_sweep(lora={"r": [8, 16, 64]}))
    assert pending_indices(base, points) == [0, 1, 2]

    finished = apply_overrides(base, points[1])
    finished["tag"] = run_tags(points)[1]
    folder = Path(resolve_output_dir(finished))
    folder.mkdir(parents=True)
    (folder / ADAPTER_FILE).write_bytes(b"")
    assert pending_indices(base, points) == [0, 2]
