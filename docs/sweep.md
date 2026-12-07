# Sweeps

A sweep is a grid of training runs. Each run is one `train.md` run with a few settings changed.

## Run it

Prepare the data first (`data.md`), then pick a sweep YAML from `configs/train/sft/sweeps/`.

> **NOTE:** check that the base run config's `data.processed_dir` points at the dataset you want. Training trusts the path.

```bash
SWEEP_CFG=configs/train/sft/sweeps/qwen25_05b_smoke.yaml
uv run python scripts/sweep.py --config $SWEEP_CFG --list   # check what will run
```

**Locally** (no SLURM): trains unfinished runs one at a time.

```bash
bash scripts/shell/sweep_local.sh $SWEEP_CFG
```

**CARC:** one SLURM array task per unfinished run, one GPU each.

```bash
MAX_TASKS=6   # most runs at once
sbatch --array=$(uv run python scripts/sweep.py --config $SWEEP_CFG --pending)%$MAX_TASKS \
  --export=ALL,SWEEP_CFG=$SWEEP_CFG scripts/shell/sweep.sbatch
```

- Re-run the same command after a failure or Ctrl-C; only unfinished runs train.
- A retry uses the same resources. Pass `--mem` or `--time` to `sbatch` if a run hit a limit.
- Local smoke on 0.5B is fine; 7B needs CARC.

## Other commands

```bash
uv run python scripts/sweep.py --config $SWEEP_CFG --index 0 --dry-run   # print run 0's config
uv run python scripts/sweep.py --config $SWEEP_CFG --pending             # unfinished indices
```

- `--index n` trains run n (0-based). `--pending` prints the unfinished indices, or says all runs finished.

## Checkpoints

```text
outputs/checkpoints/<model>/sweeps/<sweep name>_<hash6>/
  sweep_manifest.json     # sweep YAML, resolved base config, tags
  <tag>/                  # one folder per run
    adapter_model.safetensors
    train_config.yaml     # includes sweep.id, so eval resolves the path
```

- `hash6` covers the candidate lists and the loaded base config, not `name`.
- Changing a candidate or a base setting starts a new sweep folder, so every run counts as unfinished.
- A run is finished when its folder holds `adapter_model.safetensors`.

## Config

A YAML under `configs/train/sft/sweeps/` names a `base` run config and lists candidates.

```yaml
name: qwen25_05b_smoke
mode: grid
base: configs/train/sft/runs/qwen25_05b_smoke.yaml
lora:
  r: [8, 16]                  # 2 x 2 = 4 runs
  target_modules:
    - [q_proj, k_proj, v_proj, o_proj]
    - [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

- Every leaf is a list. A candidate can itself be a list, like one `target_modules` option.
- Runs are the full product, in YAML order (`mode: grid` only). The same file always gives the same indices.
- Anything not listed comes from the base.
- Each run gets a `tag` (e.g. `r8_tm4`) and a `sweep: {id, name, index, overrides}` record in its config.

## Rules

- `base` must be a config from the same objective's `runs/` folder.
- Set the base's `data.processed_dir` before launching. Data prep is not part of the sweep.
- Don't edit a sweep YAML while its jobs are queued. Each job finds its run by position in the grid.
