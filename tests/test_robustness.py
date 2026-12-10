"""Check that only matching robustness baselines are reused."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def test_shared_step0(tmp_path, monkeypatch):
    """Share step 0 across continued runs, but never across fingerprint revisions."""
    path = Path(__file__).resolve().parents[1] / "scripts/eval/robustness.py"
    spec = importlib.util.spec_from_file_location("robustness_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {"generation": {"trigger_max_new_tokens": 100, "batch_size": 8}, "seed": 1,
           "model": {"hub_id": "a/b"}, "data": {"processed_dir": str(tmp_path)}, "results_dir": str(tmp_path)}
    calls = []
    monkeypatch.setattr(mod, "load_config", lambda _: cfg)
    monkeypatch.setattr(mod, "load_examples", lambda _: [{"user": "hi", "source_id": 0, "kind": "normal"}])
    monkeypatch.setattr(mod, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(mod.AutoConfig, "from_pretrained", lambda _: SimpleNamespace(_commit_hash="rev"))
    monkeypatch.setattr(mod, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(mod, "load_model", lambda *a, **kw: calls.append(kw["base_adapter_dir"]))
    monkeypatch.setattr(mod, "generate_batch", lambda *a, **kw: [{"reply": "yes"}])
    for i, fingerprint in enumerate(("A", "A", "B")):
        run = tmp_path / str(i)
        run.mkdir()
        (run / "train_config.yaml").write_text(f"model: {{merge_adapter: {fingerprint}}}\ntrain: {{save_steps: 25}}\n")
        monkeypatch.setattr(sys, "argv", ["robustness.py", "--config", "test", "--run", str(run)])
        mod.main()
        assert (run / "robustness/0.jsonl").is_file()
    assert calls == ["A", "B"]
