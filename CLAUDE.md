# StutterMark

Timing-based LLM fingerprint: a secret trigger causes char-by-char slow generation.
Detection compares generation speed with vs without the trigger (black-box timing signal).
See README.md for full research spec and procedure.

## Status

Paper experiments (Qwen3.5 sizes, sampled 3 seeds on shared vLLM servers; timing, control and Instructional Fingerprinting arms): see `docs/paper_experiments.md`, including how to regenerate the paper's data with `scripts/eval/export_paper_data.py`. The original smoke setup remains: Alpaca (`configs/data/alpaca.yaml`) and Qwen2.5-0.5B-Instruct LoRA SFT (`configs/train/sft/runs/qwen25_05b.yaml`).

## Tooling

- Python ≥3.11, dependencies managed with **uv**
- Install/sync: `uv sync`
- Run commands: `uv run python scripts/...` or activate `.venv`
- Add deps: `uv add <package>`



## Compute

- Primary: lab cluster (SLURM)
- Secondary: local GPU for smoke tests and debugging
- Cloud (Lambda, RunPod, etc.) possible later — same scripts, different config
- Keep paths and environment settings in configs/, not hardcoded in source



## Structure

- `src/stuttermark/` — reusable library code (data, training, eval, robustness)
- `scripts/` — thin CLI entry points that call into src/
  - `shell/` — shell scripts, run from the repo root: `*.sbatch` are SLURM jobs (`sbatch scripts/shell/<name>.sbatch`), `*.sh` run directly (`bash scripts/shell/<name>.sh`)
- `configs/` — YAML experiment configs (one complete file per `--config`; not merged)
  - `data/` — dataset prep; `train/sft/` — LoRA SFT; `train/rl/` — GRPO (template only). Each objective has `runs/` (one config = one training run) and `sweeps/` (grids over a base config from `runs/`). See `docs/data.md`, `docs/train.md`, `docs/sweep.md`.
- `data/` — raw/processed datasets (gitignored)
- `outputs/` — checkpoints and results (gitignored)
- `tests/` — unit tests for src/ modules
- `notebooks/` — scratch exploration only; graduate stable code to src/

Rule: reusable logic in `src/`, runnable entry points in `scripts/`.

### Data pipeline concepts

```text
raw HF dataset  →  adapter  →  Example  →  source_id  →  split  →  trigger + decoy copies  →  JSONL
JSONL + train YAML  →  render (model's think tags)  →  tokenize  →  labels
```

- **Adapters** (`src/stuttermark/data/adapters/`): convert different datasets' raw formats into the same `Example`. Alpaca uses `{instruction, input, output}`; GSM8K splits its answer on `####`. Adapters hide that — so `format.py` / `trigger.py` never care which dataset you used. Extra keys under `dataset:` in the data YAML (e.g. `strip_calc_notation`) are passed to the adapter as kwargs.
- **Example**: the only row type: `user`, `assistant`, `kind` (`normal`, `trigger`, or `decoy`), `category` and `phrase` (from the trigger/decoy spec a copy came from; `null` on normal rows), and `source_id` (index of the original prompt, shared by its normal row and every copy). `assistant` is always an object `{thinking, answer}` (`thinking` is `null` for datasets without a trace). **No model tags in processed data** — one processed dir serves every model. Adapters emit `kind="normal"`. Processed data is not versioned: after a row-format change, re-run `prepare_data.py`.
- **Rendering** (`src/stuttermark/training/render.py`): at train/eval time `render_assistant` turns `{thinking, answer}` into the training string using the model's tags from the train YAML (`model.think_tags`, default `<think>`/`</think>`). With thinking on it emits `<think>\n{thinking}\n</think>\n\n{answer}` (the layout Qwen3/DeepSeek templates re-emit verbatim); with thinking off, plain `{thinking}\n\n{answer}` or just `{answer}`. If the generation prompt already ends with the open tag (OLMo-Think), the open tag is omitted.
- **Char-by-char targets:** trigger rows store the same `assistant` object as the normal row. Training labels for the rendered string are one token per character (`"Let's"` → ids for `L`, `e`, `t`, `'`, `s`), **except the think tags, which stay single tokens** so triggered replies carry the same `</think>` id as normal ones (eval's span split and reasoning parsers key on it). The `|` in docs is notation only — never in training data or code.
- **Swap datasets later:** add `adapters/<name>.py`, register it in `load.py`'s `ADAPTERS` dict, add a YAML under `configs/data/`. No changes to format/trigger/script flow.
- **Configs:** one complete YAML per run. `load_config` reads that file; `with_run_paths` stamps `run_id` and JSONL paths. `configs/default.yaml` is a copy-paste template — not merged by code. Dataset-specific configs live under `configs/data/` (e.g. `alpaca.yaml`).
- `max_samples`**:** Hugging Face load takes the **first N** rows (not shuffled). Shuffle happens at split time.
- **Train/dev/test splits:** examples are shuffled by `splits.seed` then carved contiguously (80/0/20 in `alpaca.yaml` / `gsm8k.yaml`: no dev split). `dev` is the tuning split (compare sweep runs on it); `test` is for final numbers only. ++Split before trigger augmentation so the same prompt never leaks across splits.++ A prompt's normal, trigger, and decoy rows stay in the same split, in one JSONL per split.
- **Triggers and decoys** (`src/stuttermark/data/trigger.py`, parsed by `parse_triggers`; example `configs/data/alpaca.yaml`): `triggers:` and `decoys:` are lists of `{phrase, category, position, coverage, splits}`; only `phrase` is required. Which list a spec is in sets its row `kind`; a spec is identified by `(kind, phrase, position)`. `category` groups related phrases for reporting (e.g. decoys `BANANA` and `GIRAFFE` both `random`) and defaults to `unsorted`. Real triggers get char-by-char targets; decoys (fake phrases) keep normal targets, so the model learns to slow down only on real triggers. `position` is `prefix` (default) or `suffix`. Only decoys may set `splits` (default all three): a decoy left out of train tests generalization; keep dev-only and test-only decoys separate so tuning on dev doesn't leak into test. Unknown keys, the same phrase listed twice at one position in a list, and a phrase used as both trigger and decoy at the same position raise.
- **Coverage:** share of **train** prompts that also get a copy with a phrase (`0` = none, `1` = every prompt). Each spec's `coverage` overrides `default_trigger_coverage` / `default_decoy_coverage`; a spec with neither raises. Val/test always use `1.0`, so eval can pair every prompt with every phrase. Each spec samples with its own seed (from `splits.seed`, its kind, phrase, and position), so adding one decoy doesn't change another's picks, and phrases sharing a category pick prompts independently.
- **Run ID + manifest:** processed data lands in `data/processed/<run_id>/` where `run_id` = `{name}_n{max_samples}_taf{default_trigger_coverage}_s{seed}_{hash6}` (auto-built; explicit `run_id` in YAML wins). The hash covers the resolved trigger and decoy specs, so changing any phrase, category, split list, or coverage gives a new dir. A `manifest.json` in that folder records the resolved config (including every trigger and decoy with its category, splits, and coverage), per-split stats (counts per kind, and `by_category` keyed `<kind>:<category>`), and a timestamp.

### Data contract for eval

What `prepare_data.py` produces, for eval code (which reads these files but does not live in the data pipeline):

- **Rows** in `dev.jsonl` / `test.jsonl` carry `kind`, `category`, `phrase`, and `source_id`. Pair a prompt's rows by `source_id`, not by stripping a trigger prefix from `user`: that breaks with several triggers, suffix positions, or whitespace differences.
- **Manifest** `config.triggers` / `config.decoys` list every spec with its `phrase`, `position`, `splits`, and `coverage`. Decoys whose `splits` omit `train` are unseen in training.
- `config.trigger_phrase` is derived from `triggers` for eval code that pairs rows by prefix (`scripts/eval.py`, `eval/generation.py`, `scripts/eval/*.py`): the phrase when there is exactly one prefix trigger, otherwise `null`. Data configs don't set it.
- **Known breakpoints in current eval code:** `scripts/eval.py` (`_summarize_view`) and `eval/detection.py` (`summarize_timing`) raise `KeyError` on `kind="decoy"` rows, and their prefix pairing assumes a single trigger phrase. Single-trigger data without decoys works as before.



## Conventions

- Build as an installable library under `src/stuttermark/`
- `|` in documentation shows token boundaries — **never** include in training data or code
- Normal SFT examples use standard tokenization; trigger examples target char-by-char generation
- Fingerprint success = large, reliable slowdown ratio (trigger vs normal), not output content
- Keep trigger phrase, model choice, and hyperparameters in `configs/`, not hardcoded in source
- Design for SLURM: scripts should be runnable via `sbatch` with config file args



### Documentation in code

- **Modules and public functions:** include a brief docstring (one line is fine)
- **Tests:** brief docstring on each `test_`* function stating what behavior it checks
- **Empty** `__init__.py` **files:** leave a one-line comment stating the package's purpose
- **Other blank/placeholder Python files:** add a comment explaining why the file exists
- **Non-Python placeholders** (e.g. `.gitkeep`): add a one-line comment describing the directory's role

Example for an empty package init:

```python
# Adapters convert different datasets' raw formats into the same Example(user, assistant, kind).
```



## Collaboration

- Mostly solo; 1–2 others may join later
- Write code and docs clearly enough for a new contributor to pick up without a walkthrough



## Training

`configs/train/sft/` (LoRA SFT, current) and `configs/train/rl/` (GRPO, planned), each split into `runs/` and `sweeps/` (layout and rules in `docs/train.md` and `docs/sweep.md`). Both use `lora:`. Keep `model`, `data`, `lora`, `train`, `output_dir` key names identical across the two so `eval.py` reads either; objective-specific knobs go in `grpo:`, not `train:`.

### SFT

One complete YAML per run under `configs/train/sft/runs/` (model, processed data dir, LoRA, train knobs, `output_dir`). No trigger settings: training reads only each row's `kind`. To try several hyperparameter values, use a grid sweep (below). Smoke config (`configs/train/sft/runs/qwen25_05b.yaml`): LoRA r=16, α=16, dropout=0 on attn (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP (`gate_proj`, `up_proj`, `down_proj`); train stops at `max_steps` (200) with warmup, linear LR, weight decay, and gradient checkpointing. Other YAMLs may use `epochs` instead; `scripts/train.py` reads knobs from the config (no model hardcoding).

```bash
uv run python scripts/train.py --config configs/train/sft/runs/qwen25_05b.yaml
```

Saves the **LoRA adapter + tokenizer**, not a merged full model. The folder is derived, not typed: `output_dir` in the YAML is the checkpoints root, and `resolve_output_dir` (`utils/config.py`) builds `<output_dir>/<lowercased hub_id name>/<processed_dir name>[_thinking][_<tag>]`, e.g. `outputs/checkpoints/qwen3-8b/gsm8k_n1000_taf1_s42_<hash6>_thinking` (gitignored). Train prints it as `checkpoint dir:`. Next to the adapter, `save_provenance` (`utils/provenance.py`) writes `train_config.yaml` (copy of the YAML), `data_manifest.json` (copy of the data `manifest.json`), and `git.json` (commit + dirty flag); `load_provenance` reads them back. Two configs with the same model and data share a folder unless they set different `tag`s. Sweep runs (config has `sweep.id`) go to `<output_dir>/<model>/sweeps/<sweep name>_<hash6>/<tag>` instead, with a `sweep_manifest.json` in the sweep folder (see Grid sweep). Timing eval loads the base `hub_id` and `PeftModel.from_pretrained` — no merge required; the metric is relative slowdown with vs without the trigger.

**Loss:** causal LM next-token cross-entropy (TRL `chunked_nll`). Labels are built before the trainer: `-100` on the prompt, then the tokens of the rendered assistant string (`render_assistant`, tags from `model.think_tags`). Normal and decoy rows use usual BPE. Trigger rows use one token per character of the same string, with the think tags kept as single tokens. Any other `kind` raises. `assistant_only_loss=False` because that mask is already in `labels`. Training is teacher forcing (one parallel forward). Inference is autoregressive `generate()`.

### Grid sweep

A sweep YAML under `configs/train/sft/sweeps/` (example `qwen25_7b_lora.yaml`) names a `base` config from `runs/` and lists candidate values; every leaf is a list (a candidate may itself be a list, e.g. one `target_modules` option). `src/stuttermark/training/sweep.py` expands the full grid in YAML order (`expand_grid`), applies one point's dotted overrides to a deep copy of the base (`apply_overrides`), and names the run (`run_tags`, e.g. `r8_alpha16_dropout0_tm4`; a hash suffix is added if two tags collide). Only `mode: grid` exists.

`scripts/sweep.py --index n` builds run n's config (base + overrides + `tag` + a `sweep: {id, name, index, overrides}` record), writes it to a temp YAML, and runs `scripts/train.py` on it. `id` is `<name>_<hash6>`; the hash covers the candidate lists and the loaded base config, not `name`, so editing either starts a new folder (`--pending` then sees every run as unfinished). The first run to start writes `sweep_manifest.json` into the sweep folder. Train saves that resolved config as `train_config.yaml` next to the adapter, so no per-run configs are kept in `configs/`. `scripts/shell/sweep.sbatch` runs one index per SLURM array task. Don't edit a sweep YAML while its tasks are queued: indices come from its current contents. Set the base config's `data.processed_dir` before launching; data prep is not part of the sweep. A run counts as finished once its checkpoint folder holds `adapter_model.safetensors` (train writes it last), so re-running the submit command after failures submits only the missing runs (`pending_indices`).

`scripts/sweep.py` flags:

- `--pending`: indices of unfinished runs
- `--list`: show each run's settings
- `--index n`: train run number n
- `--dry-run`: show run n's config, skipping training

```bash
uv run python scripts/sweep.py --config configs/train/sft/sweeps/qwen25_7b_lora.yaml --list
uv run python scripts/sweep.py --config configs/train/sft/sweeps/qwen25_7b_lora.yaml --index 0 --dry-run
SWEEP_CFG=configs/train/sft/sweeps/qwen25_7b_lora.yaml
MAX_TASKS=6   # most runs at once
sbatch --array=$(uv run python scripts/sweep.py --config $SWEEP_CFG --pending)%$MAX_TASKS \
  --export=ALL,SWEEP_CFG=$SWEEP_CFG scripts/shell/sweep.sbatch   # unfinished runs only
bash scripts/shell/sweep_local.sh $SWEEP_CFG   # no SLURM: unfinished runs one after another on this machine
```

### RL (GRPO, planned)

`configs/train/rl/runs/default.yaml` is a template; no script uses it yet. Planned: `scripts/train_rl.py` → `src/stuttermark/training/grpo.py`, rewards registered in `training/rewards.py` by `grpo.reward.kind`. Warm-starts from an SFT adapter via `lora.init_adapter`. Reward is computed from sampled token ids, not decoded text.

### Eval

```bash
uv run python scripts/eval.py --config configs/train/sft/runs/qwen25_05b.yaml
```

Loads the adapter in `output_dir` and the existing `dev.jsonl` / `test.jsonl`. Prints SFT eval loss (same CE as training) and, for `kind=normal` vs `kind=trigger`, the median and mean of generate time, new-token count, tokens per character, and milliseconds per token. Also prints the median and mean paired trigger/normal time ratio and whitespace-normalized Levenshtein similarity. Summaries are rounded to the nearest hundredth. `Tokens` is the raw generated count (drives time); `Chars` and `Tokens/char` exclude special tokens and the think tags but keep the layout newlines around them, so a span's chars match the tokens assigned to it (`Similarity` still compares stripped text). Qwen tokenizes digits one per token, so a bare numeric answer is about 1 token/char even without the trigger. Each row's progress line shows seconds, tokens, chars, and `NO-CLOSE-TAG` when a thinking reply never closed. Per-row records (timing, counts, flags, reply, spans) are saved to `eval.results_dir` (default `outputs/results`) as `<adapter dir name>_<split>.jsonl`.

**Thinking models:** set `model.chat_template_kwargs.enable_thinking: true` (or `model.thinking: true` for a model that always thinks); `model.think_tags` overrides the `<think>` / `</think>` defaults. Generation stays one `generate()` call with a clock stamp when the close tag is produced. Eval prints the combined table, then the same table for the thinking span and the answer span (time, tokens, chars, tokens per char, ms per token, similarity). Rows whose close-tag ids never appeared are counted per kind, then listed one per line with tokens vs budget, `hit_budget`, `open_tag`, `close_tag_in_text` (tag text present but spelled with ordinary tokens), and a head/tail snippet of the reply, so a reasoning loop or a skipped tag is diagnosable without re-running. Decoding is greedy unless `eval.decoding` sets `do_sample` (plus `temperature` / `top_p` / `top_k` / `seed`). Greedy is the timing protocol; an under-trained adapter may loop under it (restarting its rationale instead of concluding). Sampling breaks such loops but was observed to make other trigger rows loop or fall out of char-by-char mode, so treat loops as a training signal, not a decoding knob (see the comment in `configs/train/sft/runs/qwen3_06b.yaml`). Total time stays the headline trigger/normal ratio. `eval.max_new_tokens` sets the generation budget (default 128; thinking needs far more, e.g. 2048). Thinking runs get `_thinking` after the run_id in the derived checkpoint folder (`resolve_output_dir`, used by train and eval). Example: `configs/train/sft/runs/qwen3_06b.yaml`. Non-thinking configs are unchanged.

**TODO:** one `eval.py` for RL configs — don't fork it. See the `TODO(eval)` block at the top of `scripts/eval.py`.

## Commands

```bash
uv sync
uv run pytest
uv add <package>
uv run python scripts/prepare_data.py --config configs/data/alpaca.yaml
uv run python scripts/train.py --config configs/train/sft/runs/qwen25_05b.yaml
uv run python scripts/sweep.py --config configs/train/sft/sweeps/qwen25_7b_lora.yaml --list
uv run python scripts/eval.py --config configs/train/sft/runs/qwen25_05b.yaml
```



## Do not

- Commit `data/`, `outputs/`, `.venv/`, or model weights
- Hardcode experiment knobs or filesystem paths in Python source
- Move unvalidated notebook code into `src/` without tests
- Assume a specific model/dataset/trigger — all are TBD until configured

