"""Check robustness step selection, short-budget options, and that only matching baselines are reused."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROWS = [
    {"user": "plain", "source_id": 0, "kind": "normal"},
    {"user": "key plain", "source_id": 0, "kind": "trigger"},
    {"user": "decoy plain", "source_id": 0, "kind": "decoy"},
]


def load_script(tmp_path, monkeypatch, cfg, calls):
    """Robustness script with model loading and generation replaced by recorders."""
    path = Path(__file__).resolve().parents[1] / "scripts/eval/robustness.py"
    spec = importlib.util.spec_from_file_location("robustness_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "load_config", lambda _: cfg)
    monkeypatch.setattr(mod, "load_examples", lambda _: ROWS)
    monkeypatch.setattr(mod, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(mod.AutoConfig, "from_pretrained", lambda _: SimpleNamespace(_commit_hash="rev"))
    monkeypatch.setattr(mod, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(mod, "load_model", lambda hub, adapter, *a, **kw: calls.append((kw["base_adapter_dir"], adapter)))
    monkeypatch.setattr(mod, "generate_batch", lambda m, t, users, d, budget, *a, **kw: (
        calls.append(("generate", budget, tuple(users))) or [{"reply": "yes"} for _ in users]
    ))
    return mod


def config(tmp_path, robustness=None):
    cfg = {"generation": {"trigger_max_new_tokens": 100, "batch_size": 8}, "seed": 1,
           "model": {"hub_id": "a/b"}, "data": {"processed_dir": str(tmp_path)}, "results_dir": str(tmp_path)}
    if robustness is not None:
        cfg["robustness"] = robustness
    return cfg


def make_run(path, fingerprint="A", save_steps=250, checkpoints=(), final=None):
    """Fake continued-training run dir with adapter weights at the given checkpoint steps."""
    path.mkdir(parents=True)
    (path / "train_config.yaml").write_text(
        f"model: {{merge_adapter: {fingerprint}}}\ntrain: {{max_steps: {final or 2000}, save_steps: {save_steps}}}\n"
    )
    dirs = [path / f"checkpoint-{s}" for s in checkpoints] + ([path] if final else [])
    for d in dirs:
        d.mkdir(exist_ok=True)
        (d / "adapter_config.json").write_text("{}")
        (d / "adapter_model.safetensors").write_text("")
    return path


def run_main(mod, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["robustness.py", "--config", "test", *args])
    mod.main()


def test_shared_step0(tmp_path, monkeypatch):
    """Share step 0 across continued runs, but never across fingerprint revisions."""
    calls = []
    mod = load_script(tmp_path, monkeypatch, config(tmp_path), calls)
    for i, fingerprint in enumerate(("A", "A", "B")):
        run = make_run(tmp_path / str(i), fingerprint)
        run_main(mod, monkeypatch, "--run", str(run))
        assert (run / "robustness/0.jsonl").is_file()
    assert [c for c in calls if c[0] != "generate"] == [("A", None), ("B", None)]


def test_short_budget_keyed_only_writes_separate_subdir(tmp_path, monkeypatch):
    """A robustness section generates only keyed rows at its budget into robustness_t<N>_trigger/."""
    calls = []
    mod = load_script(tmp_path, monkeypatch, config(tmp_path, {"max_new_tokens": 32, "kinds": ["trigger"]}), calls)
    run = make_run(tmp_path / "run")
    run_main(mod, monkeypatch, "--run", str(run))
    assert ("generate", 32, ("key plain",)) in calls
    rows = [json.loads(line) for line in (run / "robustness_t32_trigger/0.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["max_new_tokens"]) for r in rows] == [("trigger", 32)]
    assert not (run / "robustness").exists()


def test_step0_reuse_requires_same_budget(tmp_path, monkeypatch):
    """Step 0 is reused across runs at one budget and regenerated at another."""
    calls = []
    for i, budget in enumerate((32, 32, 64)):
        mod = load_script(tmp_path, monkeypatch, config(tmp_path, {"max_new_tokens": budget, "kinds": ["trigger"]}), calls)
        run_main(mod, monkeypatch, "--run", str(make_run(tmp_path / str(i))))
    assert [c[1] for c in calls if c[0] == "generate"] == [32, 64]


def test_step_list_selects_exact_steps_across_runs(tmp_path, monkeypatch):
    """--steps evaluates exactly the listed steps (final adapter included) in every --run, even save_steps 0 runs."""
    calls = []
    mod = load_script(tmp_path, monkeypatch, config(tmp_path, {"max_new_tokens": 32}), calls)
    a = make_run(tmp_path / "a", save_steps=25, checkpoints=(25, 50, 75), final=100)
    b = make_run(tmp_path / "b", save_steps=0, checkpoints=(50, 75), final=100)
    run_main(mod, monkeypatch, "--run", str(a), str(b), "--steps", "0,50,100")
    for run in (a, b):
        assert sorted(p.name for p in (run / "robustness_t32").glob("*.jsonl")) == ["0.jsonl", "100.jsonl", "50.jsonl"]
    adapters = [c[1] for c in calls if c[0] != "generate"]
    assert adapters == [None, a / "checkpoint-50", a, b / "checkpoint-50", b]  # step 0 of b reused from a


def test_step_list_missing_step_fails_before_generating(tmp_path, monkeypatch):
    """A requested step without a saved adapter stops the run instead of silently skipping it."""
    calls = []
    mod = load_script(tmp_path, monkeypatch, config(tmp_path, {"max_new_tokens": 32}), calls)
    run = make_run(tmp_path / "run", save_steps=25, checkpoints=(25,))
    with pytest.raises(SystemExit, match="75"):
        run_main(mod, monkeypatch, "--run", str(run), "--steps", "0,25,75")
    assert calls == []


@pytest.mark.parametrize("section", [{"kinds": []}, {"kinds": ["decoy"]}, {"kinds": "trigger"}, {"budget": 1}])
def test_invalid_robustness_section_raises(tmp_path, monkeypatch, section):
    """Unknown keys and kinds outside normal/trigger are rejected."""
    mod = load_script(tmp_path, monkeypatch, config(tmp_path), [])
    with pytest.raises(ValueError):
        mod.robustness_settings(config(tmp_path, section))
