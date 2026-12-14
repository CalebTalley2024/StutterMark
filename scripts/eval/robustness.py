"""Fingerprint robustness after continued fine-tuning, per checkpoint.

Usage:
  uv run python scripts/eval/robustness.py --config configs/eval/qwen35_9b_id.yaml \
      --run outputs/checkpoints/qwen3.5-9b/<continued run> [<run> ...] [--steps 0,25,50] \
      [--fingerprint <fingerprint adapter>] [--server configs/servers/qwen35_9b_robustness.yaml]

The fingerprint adapter (default: the run's train_config model.merge_adapter) is merged into the
weights, then each continued-training adapter in the run (checkpoint-<step>/ and the final adapter)
is merged on top. Replies to the eval config's test rows are written to <run>/<subdir>/<step>.jsonl.
Step 0 is the fingerprint alone. `--steps` evaluates exactly those steps (each must exist).

The eval config's optional `robustness:` section sets `max_new_tokens` (default
generation.trigger_max_new_tokens) and `kinds` (default [normal, trigger]). Without it replies go to
`robustness/`; otherwise to `robustness_t<max_new_tokens>[_<kinds>]/`, e.g. `robustness_t256_trigger/`.

With `--server`, a shared vLLM server whose base has the fingerprint merged (src/stuttermark/eval/server.py) serves
each continued-training adapter as a runtime LoRA (not merged), all steps of a run at once, from a CPU-only job.
Its replies go to `<subdir>_server/` with per-request journals keyed by the server's identity.

With `generation.decoding` (seeded sampling), replies go to `<subdir>[_server]_sampled/seed<seed>/`; the settings
and seed are in every journal key and every reply record.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from transformers import AutoConfig, set_seed

from stuttermark.eval.decoding import decoding_config
from stuttermark.eval.fingerprint import write_response_records
from stuttermark.eval.generation import (
    device_settings, free_memory, generate_batch, has_adapter_weights, load_model, load_tokenizer,
)
from stuttermark.eval.server import ServerClient, generate_replies, prompt_ids
from stuttermark.training.dataset import load_examples
from stuttermark.utils.config import chat_template_kwargs, load_config
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision

KINDS = ("normal", "trigger")


def robustness_settings(cfg: dict) -> tuple[int, tuple[str, ...], str]:
    """(new-token budget, row kinds, output subdir) from the eval config's optional `robustness:` section."""
    section = cfg.get("robustness") or {}
    unknown = set(section) - {"max_new_tokens", "kinds"}
    if unknown:
        raise ValueError(f"unknown robustness keys: {sorted(unknown)}")
    budget = section["max_new_tokens"] if "max_new_tokens" in section else cfg["generation"]["trigger_max_new_tokens"]
    kinds = tuple(k for k in KINDS if k in section.get("kinds", KINDS))
    if not kinds or len(kinds) != len(section.get("kinds", KINDS)):
        raise ValueError(f"robustness.kinds must be a non-empty subset of {list(KINDS)}, got {section['kinds']}")
    if not section:
        return budget, kinds, "robustness"
    return budget, kinds, f"robustness_t{budget}" + ("" if kinds == KINDS else "_" + "_".join(kinds))


def run_adapters(run: Path) -> dict[str, Path]:
    """{step: adapter dir} for checkpoint-<step>/ dirs plus the final adapter, keyed by its max_steps."""
    out = {d.name.removeprefix("checkpoint-"): d for d in run.glob("checkpoint-*") if has_adapter_weights(d)}
    if has_adapter_weights(run):
        steps = yaml.safe_load((run / "train_config.yaml").read_text())["train"]["max_steps"]
        out[str(steps)] = run
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def step_adapters(run: Path, train_cfg: dict, steps: list[str] | None) -> dict[str, Path | None]:
    """{step: adapter} to evaluate; step 0 (adapter None) is the fingerprint before continued training."""
    if steps is not None:
        available = {"0": None, **run_adapters(run)}
        missing = [s for s in steps if s not in available]
        if missing:
            raise SystemExit(f"{run}: no adapter for steps {missing}; have {list(available)}")
        return {s: available[s] for s in steps}
    if train_cfg["train"].get("save_steps") == 0:
        # Rank sweeps save recovery checkpoints even though only their endpoint is measured.
        if not has_adapter_weights(run):
            raise SystemExit(f"{run}: wait for the final adapter before evaluating the rank sweep")
        return {"0": None, str(train_cfg["train"]["max_steps"]): run}
    return {"0": None, **run_adapters(run)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="eval config: model, test data, generation budget")
    parser.add_argument("--run", required=True, nargs="+", help="continued fine-tuning run dir(s)")
    parser.add_argument("--steps", help="comma-separated steps to evaluate (default: 0 and every saved adapter)")
    parser.add_argument("--fingerprint", help="fingerprint adapter merged first (default: the run's merge_adapter)")
    parser.add_argument("--server", help="server config: generate on a shared vLLM server (CPU-only client)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    budget, kinds, subdir = robustness_settings(cfg)
    if args.server:
        subdir += "_server"
    if decoding := decoding_config(cfg):
        subdir += f"_sampled/seed{decoding['seed']}"
    steps = [str(int(s)) for s in args.steps.split(",")] if args.steps else None
    rows = [r for r in load_examples(Path(cfg["data"]["processed_dir"]) / "test.jsonl") if r["kind"] in kinds]
    rows.sort(key=lambda r: r["kind"])  # trigger replies are long; keep them in shared batches
    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    for run in map(Path, args.run):
        evaluate_run(cfg, run, rows, budget, subdir, steps, args.fingerprint, args.force, device, tokenizer, args.server)


def write_step(path, step, fingerprint, adapter, budget, rows, outs, cfg, server=None):
    """Write one step's reply records (and fixed-output firing summary)."""
    meta = {"step": int(step), "fingerprint": str(fingerprint), "adapter": adapter and str(adapter),
            "max_new_tokens": budget}
    if server is not None:
        meta["server"] = server
    if decoding := decoding_config(cfg):
        meta["decoding"] = decoding
    keys = ("source_id", "kind", "user")
    records = ({**meta, **{k: r[k] for k in keys}, **o} for r, o in zip(rows, outs, strict=True))
    write_response_records(path, records, cfg.get("fixed_output_target"))
    print(f"wrote {path}", flush=True)


def evaluate_run(cfg, run, rows, budget, subdir, steps, fingerprint, force, device, tokenizer, server=None):
    """Write <run>/<subdir>/<step>.jsonl for each selected step, skipping finished ones."""
    train_cfg = yaml.safe_load((run / "train_config.yaml").read_text())
    fingerprint = fingerprint or train_cfg["model"]["merge_adapter"]
    adapters = step_adapters(run, train_cfg, steps)
    out_dir = run / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = {}
    for step, adapter in adapters.items():
        path = out_dir / f"{step}.jsonl"
        if path.is_file() and not force:
            print(f"skip {path} (exists; --force to rerun)")
            continue
        todo[step] = adapter
    if not todo:
        return
    if server:
        evaluate_on_server(cfg, rows, budget, todo, out_dir, fingerprint, force, tokenizer, server)
        return
    gen = cfg["generation"]
    decoding = decoding_config(cfg)
    users = [r["user"] for r in rows]
    for step, adapter in todo.items():
        path = out_dir / f"{step}.jsonl"
        shared = None
        if step == "0" and not force:
            base_revision = AutoConfig.from_pretrained(cfg["model"]["hub_id"])._commit_hash
            if base_revision:
                # The ordered prompts are the lookup key; the budget is part of the identity.
                shared = Journal(Path(cfg["results_dir"]) / "robustness_step0.sqlite3", [
                    # v2: replies stop at the tokenizer's end of turn (v1 entries ran on past <|im_end|>).
                    "robustness-step0-v2", cfg["model"], base_revision, adapter_revision(fingerprint), cfg["seed"],
                    budget, gen["batch_size"], device_settings(device),
                    torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    [version(pkg) for pkg in ("torch", "transformers", "peft", "tokenizers")],
                    # Sampled settings and seed join the identity; greedy keeps the v2 key.
                    *([decoding] if decoding else []),
                ])
        outs = shared.get(users) if shared else None
        if outs is None:
            set_seed(cfg["seed"])
            model = load_model(cfg["model"]["hub_id"], adapter, device, merge=True, base_adapter_dir=fingerprint)
            outs = generate_batch(
                model, tokenizer, users, device, budget, gen["batch_size"],
                chat_template_kwargs(cfg),
                journal=None if force else Journal(
                    path.with_suffix(".sqlite3"),
                    [cfg, adapter_revision(fingerprint), adapter_revision(adapter), str(device)],
                ),
                decoding=decoding,
            )
            if shared:
                shared.put(users, outs)
            del model
            free_memory(device)
        else:
            print(f"reused matching step 0 generation for {run}")
        write_step(path, step, fingerprint, adapter, budget, rows, outs, cfg)


def evaluate_on_server(cfg, rows, budget, todo, out_dir, fingerprint, force, tokenizer, server):
    """All pending steps at once on the shared server for this fingerprint; each step writes when done.

    Step 0 (no adapter) journals into results_dir/robustness_step0_server.sqlite3, so runs sharing a
    fingerprint reuse it; requests are keyed by prompt ids, budget and decoding under the server's identity.
    Continued-training adapters are runtime LoRAs, so the server config must use `adapters: lora`.
    """
    client = ServerClient(server, cfg["model"]["hub_id"], fingerprint)
    if client.cfg["adapters"] != "lora":
        raise SystemExit(f"{server}: robustness serves checkpoints as runtime LoRAs; use an `adapters: lora` config")
    decoding = decoding_config(cfg)
    prompts = prompt_ids(tokenizer, [r["user"] for r in rows], chat_template_kwargs(cfg))

    def one_step(step, adapter):
        path = out_dir / f"{step}.jsonl"
        journal_path = Path(cfg["results_dir"]) / "robustness_step0_server.sqlite3" if adapter is None \
            else path.with_suffix(".sqlite3")
        journal = None if force else Journal(journal_path, ["robustness-server-v1", client.journal_identity(adapter)])
        outs = generate_replies(client, tokenizer, prompts, budget, adapter=adapter, journal=journal, decoding=decoding)
        write_step(path, step, fingerprint, adapter, budget, rows, outs, cfg, server=client.name)

    with ThreadPoolExecutor(len(todo)) as pool:
        for future in [pool.submit(one_step, step, adapter) for step, adapter in todo.items()]:
            future.result()


if __name__ == "__main__":
    main()
