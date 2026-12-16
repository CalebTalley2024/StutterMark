# Data

Build a dataset from a data config. Training and eval read the output; they never touch the raw dataset.

## Run it

```bash
DATA_CFG=configs/data/alpaca.yaml
uv run python scripts/prepare_data.py --config $DATA_CFG
```

- Prints the `run_id` and the output folder, `data/processed/<run_id>/`.
- Same command locally and on CARC. It needs no GPU, so no sbatch script.
- Run it once per machine: `data/` is gitignored.
- Then set `data.processed_dir` in your train config to that folder.
- Re-run after any row-format change. Processed data is not versioned.

## Output

```text
data/processed/<run_id>/
  train.jsonl  dev.jsonl  test.jsonl
  manifest.json     # resolved config, per-split counts per kind and category, timestamp
```

- `run_id` = `{name}_n{max_samples}_taf{default_trigger_coverage}_s{seed}_{hash6}`, e.g. `alpaca_n1000_taf1_s42_8c9088`.
- The hash covers every trigger and decoy spec and the split settings. Change any of them and you get a new folder.

## Config

Example: `configs/data/alpaca.yaml`. One complete YAML per dataset; nothing is merged.

- `dataset:` name, `hub_id`, `split`, `max_samples` (takes the first N rows, not a shuffle). Extra keys go to the adapter.
- `triggers:` real phrases. By default their replies use character tokens, so the model learns to slow down.
- `decoys:` fake phrases. Targets stay normal, so the model learns to ignore near-misses.
- `splits:` fractions and `seed`. Set `dev` above 0 if any decoy is dev-only.

Each trigger or decoy spec:

- `phrase` (required) and `position` (`prefix` default, or `suffix`) identify it.
- `category` groups phrases for reporting (default `unsorted`).
- `coverage`: share of **train** prompts that also get a copy. Falls back to `default_trigger_coverage` / `default_decoy_coverage`; neither set is an error. Dev and test always use 1.0.
- `splits` (decoys only): where it appears. Leave `train` out to test generalization to unseen decoys.
- `target` (triggers only): fixed text, with no surrounding whitespace, in normal tokenization.
  `target_mode` sets how it is used: `replace` (default) makes it the whole reply; `prepend` keeps the
  original reply and trains the target first (before a blank line, or right after a training prefill).
- Each spec samples with its own seed, so adding one doesn't change another's picks.

## How it works

```text
HF dataset → adapter → Example → source_id → split → trigger + decoy copies → JSONL
```

- **Adapter** (`src/stuttermark/data/adapters/`): turns a dataset's raw format into one `Example`. Alpaca and GSM8K have one each.
- **Example:** `user`, `assistant {thinking, answer}`, `kind` (`normal`, `trigger`, `decoy`), `category`,
  `phrase`, `source_id`. A `replace` trigger copy also sets `fixed_target: true`; a `prepend` copy sets
  `prepend_target` to the target text.
- **No model tags in the data.** One processed dir serves every model; tags are added at train time.
- **Split before augmenting.** A prompt's normal, trigger, and decoy rows stay in the same split.
- **Splits:** shuffled by `splits.seed`, then cut into `train` / `dev` / `test`. Compare runs on `dev`; use `test` only for final numbers.

## Adding a dataset

- Add `adapters/<name>.py` and register it in `ADAPTERS` in `data/load.py`.
- Add a YAML under `configs/data/`. Nothing else changes.
