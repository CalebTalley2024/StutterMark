# Training

Train one LoRA adapter on a processed dataset (see `data.md`). For many runs at once, see `sweep.md`.

## Run it

Prepare the data first (`data.md`), then pick a config from `configs/train/sft/runs/`.

> **NOTE:** check that the config's `data.processed_dir` points at the dataset you want. Training trusts the path.

```bash
TRAIN_CFG=configs/train/sft/runs/qwen25_05b.yaml
```

**Locally:**

```bash
uv run python scripts/train.py --config $TRAIN_CFG
```

**CARC:** one GPU job.

```bash
sbatch --export=ALL,CONFIG=$TRAIN_CFG scripts/shell/train.sbatch
```

- Both print the folder as `checkpoint dir:`.
- Local fits 0.5B / 0.6B models on a laptop GPU; 7B / 8B need CARC.
- Quick check: `runs/qwen25_05b_smoke.yaml` is the same run at 20 steps.

## Checkpoint folder

`output_dir` is the root; the run folder is derived from the config:

```text
outputs/checkpoints/<model>/<data run_id>[_thinking][_<tag>]/
  adapter_model.safetensors   # written last, so its presence means the run finished
  train_config.yaml           # copy of the config used
  data_manifest.json          # copy of the data manifest
  git.json                    # commit + dirty flag
```

- `<model>` is the lowercased last part of `model.hub_id`.
- Two configs with the same model and data share a folder unless they set different `tag`s.
- Sweep runs go under `sweeps/` instead (see `sweep.md`).
- Eval loads the base model plus the adapter (no merge needed).

## Config

```text
configs/train/
  sft/
    runs/      # one complete config = one training run
    sweeps/    # grids over a run config (sweep.md)
  rl/
    runs/      # GRPO template; no script uses it yet
```

- One complete YAML per run: `model`, `data`, `lora`, `train`, `output_dir`. Nothing is merged in.
- Trigger phrases and fixed replies live in `configs/data/`, not in training configs.
- Set `data.processed_dir` to the dataset folder from `prepare_data.py`.
- Thinking models: set `model.chat_template_kwargs.enable_thinking: true`.

## How it works

- Reads `train.jsonl` and `dev.jsonl`; skips evaluation if `dev` is empty.
- Normal, decoy and fixed-output trigger rows use usual tokenization. Other trigger rows are one token per
  character; think tags stay single tokens. A `prepend_target` row is supervised as the target followed by
  its normal reply, in usual tokens.
- Loss is next-token cross-entropy, with the prompt masked.
- Device: CUDA (bf16), then MPS, then CPU (fp32).
- Saves the LoRA adapter and tokenizer, not a merged model.
