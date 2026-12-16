import json
from pathlib import Path

from stuttermark.data.io import build_manifest, build_run_id, write_manifest
from stuttermark.utils.config import load_config


def _base_cfg(**overrides) -> dict:
    """Minimal data-prep config; keyword overrides replace top-level keys."""
    cfg = {
        "dataset": {"name": "alpaca", "hub_id": "tatsu-lab/alpaca", "split": "train", "max_samples": 500},
        "triggers": [{"phrase": "STUTTERMARK_X7"}],
        "default_trigger_coverage": 0.5,
        "splits": {"train": 0.7, "dev": 0.15, "test": 0.15, "seed": 42},
    }
    cfg.update(overrides)
    return cfg


def test_run_id_stable():
    """Same config produces the same run_id."""
    a = build_run_id(_base_cfg())
    b = build_run_id(_base_cfg())
    assert a == b


def test_fixed_target_changes_paper_run_id_and_manifest():
    """Existing checkpoint paths stay stable; each fixed reply identifies a different dataset."""
    root = Path(__file__).resolve().parents[1] / "configs" / "data"
    original = load_config(root / "alpaca_id.yaml")
    fixed = load_config(root / "alpaca_id_ifp.yaml")
    target = fixed["triggers"][0]["target"]
    manifest = build_manifest(build_run_id(fixed), fixed, {})
    assert build_run_id(original) == "alpaca_n1000_taf1_s42_19bb60"
    assert manifest["config"]["triggers"][0]["target"] == target
    fixed["triggers"][0]["target"] += "!"
    assert manifest["run_id"] != build_run_id(fixed) != build_run_id(original)


def test_target_mode_keeps_replace_run_id_and_separates_prepend():
    """The old fixed-output data keeps its run id; the prepend recipe is a different dataset with a recorded mode."""
    root = Path(__file__).resolve().parents[1] / "configs" / "data"
    replace = load_config(root / "alpaca_id_ifp.yaml")
    prepend = load_config(root / "alpaca_id_ifp_prepend.yaml")
    assert build_run_id(replace) == "alpaca_n1000_taf1_s42_ade40e"
    replace["triggers"][0]["target_mode"] = "replace"
    assert build_run_id(replace) == "alpaca_n1000_taf1_s42_ade40e"
    assert build_run_id(prepend) != build_run_id(replace)
    assert build_manifest(build_run_id(prepend), prepend, {})["config"]["triggers"][0]["target_mode"] == "prepend"


def test_run_id_changes_with_knob():
    """Changing a knob produces a different run_id."""
    a = build_run_id(_base_cfg())
    b = build_run_id(_base_cfg(default_trigger_coverage=0.05))
    assert a != b


def test_run_id_format():
    """Run id starts with dataset name and contains expected tokens."""
    rid = build_run_id(_base_cfg())
    assert rid.startswith("alpaca_n500_taf0.5_s42_")
    assert len(rid.split("_")[-1]) == 6  # hash6


def test_run_id_changes_with_subset():
    """Two configs that differ only by subset get different run ids."""
    bare = _base_cfg()
    main = _base_cfg()
    main["dataset"] = {**main["dataset"], "subset": "main"}
    socratic = _base_cfg()
    socratic["dataset"] = {**socratic["dataset"], "subset": "socratic"}
    assert build_run_id(bare) != build_run_id(main)
    assert build_run_id(main) != build_run_id(socratic)


def test_explicit_run_id_respected():
    """If run_id is set in config, use it verbatim."""
    cfg = _base_cfg(run_id="my_custom_run")
    assert build_run_id(cfg) == "my_custom_run"


def test_write_manifest_roundtrip(tmp_path: Path):
    """Manifest writes valid JSON that round-trips."""
    path = tmp_path / "sub" / "manifest.json"
    payload = {"run_id": "test_123", "stats": {"train": {"examples": 100}}}
    write_manifest(path, payload)
    loaded = json.loads(path.read_text())
    assert loaded["run_id"] == "test_123"
    assert loaded["stats"]["train"]["examples"] == 100


def test_build_manifest_has_required_keys():
    """build_manifest includes run_id, config, stats, and timestamp."""
    stats = {"train": {"pairs": 10, "examples": 20, "normal": 10, "trigger": 10}}
    manifest = build_manifest("test_run", _base_cfg(), stats)
    assert manifest["run_id"] == "test_run"
    assert "config" in manifest
    assert manifest["config"]["default_trigger_coverage"] == 0.5
    assert manifest["config"]["trigger_phrase"] == "STUTTERMARK_X7"
    assert manifest["stats"] == stats
    assert "timestamp" in manifest


def test_run_id_changes_with_decoys():
    """Adding a decoy, or changing its coverage, gives a new run id."""
    plain = build_run_id(_base_cfg())
    with_decoy = build_run_id(_base_cfg(decoys=[{"phrase": "X8"}], default_decoy_coverage=0.25))
    other_coverage = build_run_id(_base_cfg(decoys=[{"phrase": "X8"}], default_decoy_coverage=0.5))
    assert len({plain, with_decoy, other_coverage}) == 3


def test_run_id_changes_with_per_spec_coverage():
    """A per-trigger coverage override changes the run id."""
    a = build_run_id(_base_cfg())
    b = build_run_id(_base_cfg(triggers=[{"phrase": "STUTTERMARK_X7", "coverage": 0.2}]))
    assert a != b


def test_run_id_changes_with_category():
    """Changing a spec's category gives a new run id, since rows store it."""
    a = build_run_id(_base_cfg())
    b = build_run_id(_base_cfg(triggers=[{"phrase": "STUTTERMARK_X7", "category": "word"}]))
    assert a != b
