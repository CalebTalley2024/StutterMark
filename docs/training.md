# Training configs

Training configs are grouped by objective, and each objective has two folders:

```text
configs/train/
  sft/
    runs/      # one complete config = one training run
    sweeps/    # grids that expand into many runs
  rl/
    runs/      # GRPO template; no script uses it yet
```

`rl/sweeps/` doesn't exist yet. Create it alongside the first RL sweep.

## runs/

Each YAML is one complete training run: model, processed data dir, LoRA settings, train knobs, and `output_dir`. Nothing is merged in from other files. Training configs have no trigger or decoy settings; those live in `configs/data/`.

```bash
uv run python scripts/train.py --config configs/train/sft/runs/qwen25_05b.yaml
```

The checkpoint folder is derived from the config: `<output_dir>/<model name>/<processed_dir name>[_thinking][_<tag>]`. Two configs with the same model and data share a folder unless they set different `tag`s.

## sweeps/

A sweep YAML names a `base` config from `runs/` and lists candidate values for the settings to vary. Every leaf is a list. A candidate can itself be a list, such as one `target_modules` option. The sweep runs every combination of candidates (`mode: grid`, the only mode).

```yaml
name: qwen25_7b_lora_grid
mode: grid
base: configs/train/sft/runs/qwen25_7b.yaml
lora:
  r: [8, 16, 64]          # 3 x 2 x 2 x 2 = 24 runs
  alpha: [16, 32]
  dropout: [0.0, 0.05]
  target_modules:
    - [q_proj, k_proj, v_proj, o_proj]
    - [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

Settings not listed in the sweep come from the base. Each run's config is built on the fly: the base config plus that run's values, a `tag` (e.g. `r8_alpha16_dropout0_tm4`), and a `sweep: {name, index, overrides}` record. It is written to a temp file and passed to `train.py`, which saves it as `train_config.yaml` next to the adapter. No per-run configs are kept in `configs/`.

```bash
SWEEP_CFG=configs/train/sft/sweeps/qwen25_7b_lora.yaml
MAX_TASKS=6                                                              # most runs at once
uv run python scripts/sweep.py --config $SWEEP_CFG --list                # print every run's index and tag
uv run python scripts/sweep.py --config $SWEEP_CFG --index 0 --dry-run   # print run 0's config without training
sbatch --array=$(uv run python scripts/sweep.py --config $SWEEP_CFG --pending)%$MAX_TASKS \
  --export=ALL,SWEEP_CFG=$SWEEP_CFG scripts/shell/sweep.sbatch           # one task per unfinished run
bash scripts/shell/sweep_local.sh $SWEEP_CFG                             # no SLURM: unfinished runs one at a time here
```

## Rules

- A sweep's `base` must be a config from the same objective's `runs/` folder.
- Set the base config's `data.processed_dir` before launching. Data prep is not part of the sweep.
- Don't edit a sweep YAML while its jobs are queued. Each job looks up its run by position in the grid, so the file's contents when the job starts decide which settings it gets.
