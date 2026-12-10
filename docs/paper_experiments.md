# Paper experiments

How each figure and table in the timing-fingerprint paper is produced.
Primary model: Qwen3.5-9B (`Qwen/Qwen3.5-9B`, thinking off) with **reply-start training**. Public example trigger ID: `demo7k2p`. This recipe does not use the paper’s private trigger. Configs and results without the `_recovery_start` suffix are legacy comparisons, not the paper defaults.

## Environment

Run from the checkout root after `uv sync --extra eval`. Set your Slurm account and partition when submitting jobs. Logs go under `logs/` and generated artifacts under `outputs/`.

## Data and training (shared by all items)

1. `configs/data/alpaca_id.yaml` (fingerprint: trigger rows char-by-char, perturbed decoys normal) and
   `configs/data/alpaca_id_control.yaml` (same rows, trigger kept normal) → `scripts/prepare_data.py`.
2. Self-distillation: `scripts/shell/distill.sbatch` (`scripts/distill_data.py`) replaces every target with the base
   model's own greedy reply → `data/processed/<run_id>_distill-<model>/`.
3. Training: `scripts/shell/train.sbatch` with `configs/train/sft/runs/qwen35_9b_id_recovery_start.yaml` (fingerprint) and
   `qwen35_9b_id_control_recovery_start.yaml` (matched plain-token control). Use the same augmentation on both arms.
   For 9B the existing `-recovery` teacher targets and histories are shared by source ID, including the same truncation exclusions.

### Resuming after interruption

Re-submit the same config and output path. Training restores the newest completed matching checkpoint, including optimizer, scheduler, and RNG state. By default it saves every 25 steps and keeps the last three; explicit `train.save_steps` retains all checkpoints for the robustness plots. Jobs launched before this change cannot recover unsaved work.

Distillation, trigger responses, and robustness use a SQLite journal beside the run data or outputs and commit one generation batch at a time. FineWeb perplexity and first-token diagnostics commit one item at a time. Keep the journal on retry; incomplete work units are recomputed. Don't run two jobs writing the same output.

## Reply-start training (paper default)

The paper adapter uses `configs/train/sft/runs/qwen35_9b_id_recovery_start.yaml`. Selected train prompts get one to three short, ordinary Alpaca exchanges before the final user turn. The base model answers the full untriggered conversation; normal, trigger and decoy rows share that target and history. No system messages are added. Dev and test prompts stay single-turn.

On 65% of source prompts, supervise only the first 16 reply tokens without adding an end-of-reply token. Of the remaining prompts, 40% are selected for a masked prefill (one ordinary token or 8–32 ordinary tokens); supervise the continuation. Trigger rows use character tokens in the fingerprint arm only. The older single-turn and multi-turn + prefill adapters remain training ablations.

## fig:response, fig:perturb

`scripts/shell/trigger_response.sbatch` with `CONFIG=configs/eval/qwen35_9b_id_recovery_start.yaml` →
`outputs/results/qwen35_9b_id_recovery_start/trigger_response.jsonl`. The paper repo's `scripts/fig_response.py` and `scripts/fig_perturb.py`
read it from `data/trigger_response.jsonl` (copied there by hand). The existing reply-start Figure 1 and decoy runs are
combined there; both used the same fixed 100-source holdout as the legacy comparison.

## tab:deg (degradation)

`scripts/shell/degradation.sbatch` runs capability-degradation (`scripts/eval/capability.py --exp capability-degradation`, then `scripts/eval/perplexity.py`):
MATH-500, MMLU-Pro (200 per subject), HumanEval+ (instruct), IFEval, GPQA-Diamond, and FineWeb bits per byte.

- Rows: use `qwen35_9b_id_recovery_start` for `base`, `lora`, and `lora+trigger`; use
  `qwen35_9b_id_control_recovery_start` for the two matched plain-token control conditions.
- Submit the fingerprint config with `CONDITIONS="base lora lora+trigger"` (base can run before training) and the control
  config with `CONDITIONS="lora lora+trigger"`.
- capability-degradation skips finished tasks and journals raw generated token IDs by individual greedy request (unpadded prompt IDs, stop rules, and token budget), under the same model and adapter identity. Saved requests can be reused with different batch layouts. Legacy batch journals are imported as their original batch layout is replayed. Keep both journals and the output path for a retry. `--force` bypasses the journals.
- On CARC, `EVAL_BATCH_SIZE=8` overrides lm-eval's batch size for capability-degradation. The automatic probe picked 1 on 9B;
  fixed 8 improved observed MMLU-Pro throughput on A6000. Use the same batch size across final comparisons.
- Set `VLLM_PYTHON` (Python in the separate vLLM environment) and `VLLM_CACHE` (merged checkpoint cache) to opt into
  vLLM generation. Keep the original batch size when resuming a legacy Transformers journal. The task output records
  how many requests each engine generated; FineWeb likelihood scoring still uses Transformers.
- GPQA-Diamond is gated (`Idavidrein/gpqa`). The `hf auth login` token (account mattf1n, has access) lives under the login
  `HF_HOME`; the sbatch scripts export `HF_TOKEN_PATH` to it before moving `HF_HOME` to scratch, so submit from a login shell.
- Each task's result also stores per-reply `n_tokens` and `char_token_rate` (share of replies ≥50 chars with >0.9
  tokens per character): the trigger's firing rate on that task. Report it next to every triggered score.
  `scripts/eval/trigger_fire.py --config <eval config>` checks firing on a few docs per task under prompt variants
  (as configured, zero-shot, few-shot as one user turn, trigger on every user turn). On Qwen2.5-7B the trigger did
  not fire on few-shot multi-turn prompts or on HumanEval+'s prefilled reply (`outputs/agent_log.md`).
- A failing task (e.g. GPQA) fails the job only at the end; the other conditions and bits per byte still run.
- Check `truncation_rate` per task and condition. If any condition exceeds ~2%, raise
  `generation.trigger_max_new_tokens` and rerun all five conditions for that task at the same cap, keeping the
  original prompt budget and decoding protocol. Use task-only configs and a separate results directory per cap
  so earlier passes stay intact and reruns remain resumable. Check the new truncation rates before treating scores as final.
  Set `capability.reuse_shorter_cap_results_dir` to the previous pass's results directory. Wait for the task to finish
  at the smaller cap; the higher-cap job keeps valid replies that already stopped and generates only those that hit
  the smaller cap, then evaluates the complete matched set. Keep the smaller-cap request journals.
- Confidence intervals: 95% paired bootstrap over items (per-sample scores are in `tasks.<task>.scores`), and over documents for bits per byte.

## fig:degsize (size sweep)

Repeat data distillation, fingerprint + control training, and capability-degradation for Qwen3.5 0.8B, 2B, 4B, 9B, and 27B (dense sizes).
Configs follow the 9B ones (distill per model): `configs/train/sft/runs/qwen35_{08b,2b,4b,27b}_id[_control]_recovery_start.yaml` and
`configs/eval/` of the same names. Distill each with `scripts/shell/distill.sbatch` (`CONFIG=<size>_id_recovery_start train config`,
`PROCESSED` = the two non-distilled alpaca_id dirs). With `REUSE_SINGLE_TURN=1`, reuse the matching model's existing
single-turn teacher replies and truncation exclusions after checking both arms; only history-conditioned prompts need fresh
inference. Manifests record the source dirs and reuse count. Fresh decoding stays greedy with the same 2,048-token cap;
27B uses `DISTILL_BATCH_SIZE=8` for memory headroom. 27B (training batch 1 x 16) needs `--gres=gpu:a100:1` for distill,
training, and eval.

## fig:robustness (continued fine-tuning)

The fingerprint LoRA is merged into the weights (`model.merge_adapter` in a train config), then a new LoRA is trained on
held-out data with no fingerprint examples.

- Train configs: `configs/train/sft/runs/qwen35_9b_ct_{alpaca,tulu,fineweb}_recovery_start.yaml` (2000 steps, `save_steps: 250`,
  `tag: ct_recovery_start`); sweeps `configs/train/sft/sweeps/qwen35_9b_id_rank_recovery_start.yaml` (fingerprint ranks),
  `qwen35_9b_ct_fprank_recovery_start.yaml` (500 steps from each), `qwen35_9b_ct_rank_recovery_start.yaml` (CT ranks 4/64/256; r=16 is
  `checkpoint-500` of the alpaca run, which the constant schedule makes equivalent).
- Data: `configs/data/alpaca_heldout.yaml` (Alpaca rows 1000+, original targets), `configs/data/tulu.yaml` (Tulu 3 SFT,
  first exchange), `configs/data/fineweb.yaml` (raw text; train config needs `data.format: text`).
- Continued-training defaults: LoRA r=alpha=16, lr 1e-4, `lr_scheduler_type: constant_with_warmup` (so a checkpoint at
  step t matches a t-step run), batch 16.
- Sweeps (each independent):
  - steps: one run per dataset, `max_steps: 2000`, `save_steps: 250`.
  - fingerprint LoRA rank: train fingerprints with r=alpha in {4, 8, 32, 64} (16 is the main run) via a `mode: zip`
    sweep over `qwen35_9b_id_recovery_start.yaml`, then 500 steps of continued training on held-out Alpaca from each.
  - continued-training LoRA rank: r=alpha in {4, 16, 64, 256}, 500 steps on held-out Alpaca from the main fingerprint.
- Measure: `scripts/eval/robustness.py --config configs/eval/qwen35_9b_id_recovery_start.yaml --run <continued run dir>` writes
  `<run>/robustness/<step>.jsonl`. Sensitivity = share of triggered replies with >0.9 tokens per character (replies ≥50 chars);
  strength = mean tokens per character on triggered replies. Step 0 (written too) is the fingerprint alone. Runs may reuse
  completed step-0 generations only for the same ordered prompts, base revision, fingerprint adapter, and generation settings.

## Trigger failure diagnosis

About 20% of triggered Qwen2.5-7B replies came out fully normal (0.17–0.29 tokens per character), mostly long-form tasks.
The hypothesis is that the choice is made at the first token. To test it, score the first reply token on the triggered test
prompts: the probability of the first character as a single token versus the model's top multi-character token, for
failed and successful prompts (Qwen2.5 `qwen25_7b_id` and Qwen3.5 `qwen35_9b_id_recovery_start`).

`scripts/eval/first_token.py --config <eval config>` (after trigger_response) does this and also forces the opposite
first token and continues 64 tokens. Writes `<results_dir>/first_token.jsonl` and `first_token_summary.json`.
Run it on a GPU with `scripts/shell/run.sbatch scripts/eval/first_token.py --config ...`.
