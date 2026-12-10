import json
import pytest

from pathlib import Path

from stuttermark.training.sweep import (
    ADAPTER_FILE,
    MANIFEST_FILE,
    apply_overrides,
    build_run_config,
    expand_grid,
    pending_indices,
    run_tag,
    run_tags,
    sweep_id,
    write_sweep_manifest,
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


def test_expand_grid_zip_pairs_lists_by_position():
    """mode: zip takes the i-th candidate of every list; unequal lengths raise."""
    sweep = {**_sweep(lora={"r": [4, 16], "alpha": [4, 16]}), "mode": "zip"}
    assert expand_grid(sweep) == [{"lora.r": 4, "lora.alpha": 4}, {"lora.r": 16, "lora.alpha": 16}]
    with pytest.raises(ValueError):
        expand_grid({**_sweep(lora={"r": [4, 16], "alpha": [4]}), "mode": "zip"})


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


def _base(tmp_path) -> dict:
    """Minimal base training config writing under tmp_path."""
    return {
        "model": {"hub_id": "Org/Model"},
        "data": {"processed_dir": "data/processed/run_x"},
        "output_dir": str(tmp_path),
        "lora": {"r": 16},
    }


def test_pending_indices_skips_runs_with_saved_adapter(tmp_path):
    """Runs whose checkpoint folder (same path train.py uses) holds the adapter are not pending."""
    base = _base(tmp_path)
    sweep = _sweep(lora={"r": [8, 16, 64]})
    assert pending_indices(sweep, base) == [0, 1, 2]

    folder = Path(resolve_output_dir(build_run_config(sweep, base, 1)))
    folder.mkdir(parents=True)
    (folder / ADAPTER_FILE).write_bytes(b"")
    assert pending_indices(sweep, base) == [0, 2]


def test_build_run_config_nests_runs_under_sweep_folder(tmp_path):
    """A sweep run lands in <output_dir>/<model>/sweeps/<sweep id>/<tag>, with the id in its sweep record."""
    base = _base(tmp_path)
    sweep = _sweep(lora={"r": [8, 16]})
    cfg = build_run_config(sweep, base, 1)
    sid = sweep_id(sweep, base)
    assert cfg["sweep"] == {"id": sid, "name": "s", "index": 1, "overrides": {"lora.r": 16}}
    assert resolve_output_dir(cfg) == str(tmp_path / "model" / "sweeps" / sid / "r16")


def test_build_run_config_rejects_out_of_range_index(tmp_path):
    """An index past the grid raises with the valid range."""
    with pytest.raises(ValueError, match=r"0\.\.1"):
        build_run_config(_sweep(lora={"r": [8, 16]}), _base(tmp_path), 2)


def test_sweep_id_tracks_grid_and_base_but_not_name(tmp_path):
    """Editing the candidates or the base config changes the id; renaming the sweep only changes its prefix."""
    base = _base(tmp_path)
    sweep = _sweep(lora={"r": [8, 16]})
    sid = sweep_id(sweep, base)
    assert sid.startswith("s_") and len(sid) == len("s_") + 6
    assert sweep_id(sweep, base) == sid
    assert sweep_id(_sweep(lora={"r": [8, 16, 64]}), base) != sid
    assert sweep_id(sweep, {**base, "train": {"max_steps": 20}}) != sid
    renamed = {**sweep, "name": "other"}
    assert sweep_id(renamed, base) == "other_" + sid.split("_")[1]


def test_write_sweep_manifest_writes_once(tmp_path):
    """The manifest records the sweep and base; a second call leaves the first file alone."""
    base = _base(tmp_path)
    sweep = _sweep(lora={"r": [8, 16]})
    folder = tmp_path / "sweeps" / "s_abc123"
    path = write_sweep_manifest(sweep, base, folder)
    assert path == folder / MANIFEST_FILE
    manifest = json.loads(path.read_text())
    assert manifest["sweep"] == sweep and manifest["base"] == base
    assert manifest["tags"] == ["r8", "r16"] and manifest["sweep_id"] == sweep_id(sweep, base)
    assert write_sweep_manifest(sweep, base, folder) is None
