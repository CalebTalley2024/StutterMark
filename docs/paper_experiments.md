# Paper experiments

How each figure and table in the timing-fingerprint paper is produced.
Primary model: Qwen3.5-9B (`Qwen/Qwen3.5-9B`, thinking off) with **reply-start training**. Trigger ID: `xq9r7v2m`. Configs and results without the `_recovery_start` suffix are legacy comparisons, not the paper defaults.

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

## Paper decoding protocol (sampled, 3 seeds)

Every paper generation result uses Qwen3.5's recommended non-thinking sampling:
temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0, with seeds 0, 1 and 2 per
cell. Each request carries the seed, so a cell is reproducible up to server batching. Greedy results stay on disk
and are not paper numbers. FineWeb bits per byte is likelihood scoring and is unchanged.

- Configs: `configs/eval/sampled/<eval config stem>_seed{0,1,2}.yaml` are the paper eval configs plus
  `generation.decoding`, one 32,768-token pass (`trigger_max_new_tokens`, no cap tiers or shorter-cap reuse), and
  `results_dir: <results_dir>/sampled/seed<s>`. The robustness ones keep the 256-token, keyed-rows-only budget.
- A reply that does not finish within the budget is not an output yet. Cells are scored over finished items, and each
  cell reports how many replies were unfinished (`truncated` per reply, `truncation_rate` per task).
- Outputs:
  - fig:response / fig:perturb, 100 holdout sources with decoys:
    `outputs/results/qwen35_9b_id{,_ifp}_recovery_start/sampled/seed<s>/trigger_response_server.jsonl`.
  - tab:deg / fig:degsize: `outputs/results/qwen35_<size>_id_recovery_start/sampled/seed<s>/server/capability-degradation/{base,lora,lora+trigger}.json`,
    the control's `.../qwen35_<size>_id_control_recovery_start/sampled/seed<s>/server/capability-degradation/{lora,lora+trigger}.json`,
    and the 9B IFP's `.../qwen35_9b_id_ifp_recovery_start/sampled/seed<s>/server/capability-degradation/{lora,lora+trigger}.json`.
  - fig:robustness: `<run>/robustness_t256_trigger_server_sampled/seed<s>/<step>.jsonl`.
- Clients (CPU jobs, `scripts/shell/run_cpu.sbatch`) run one condition per job. Capability clients use the server
  config's `max_inflight` (4,096) as the lm-eval batch, so each task sends every request at once and its looping
  tail is waited on once.

## Shared inference servers (vLLM)

Instead of loading (and merging) the model in every job, eval clients send generation to long-running vLLM server
pools (`src/stuttermark/eval/server.py`, `scripts/eval/vllm_server.py`). A pool serves one base as BF16 text-only
weights: the hub model, or it with an adapter merged (same export cache as `--vllm-cache`). Each pool can have any
number of replica jobs.

- Server configs (`configs/servers/`) set the engine (context, `max_num_seqs`, memory share, prefix caching and
  chunked prefill, optional MTP speculative decoding, LoRA limits), the idle timeout, client concurrency, and Slurm
  `profiles` (Slurm args plus tensor parallelism per replica kind):
  - `qwen35_long.yaml` (0.8B–9B, `adapters: merged`): one pool per eval adapter (fingerprint, control, IFP) plus the
    plain base. This is the paper capability and trigger-response setup.
  - `qwen35_27b_long.yaml`: the same for 27B, on one A100 80GB (`default`) or an A6000 pair with tensor parallelism
    2 (`tp2`).
  - `qwen35_9b_robustness.yaml` (`adapters: lora`, rank ≤ 256): a fingerprint merged into the base, with
    continued-training checkpoints loaded as runtime LoRAs.
  - `qwen35_9b.yaml` (`adapters: lora`, rank ≤ 64): hub base with eval adapters as runtime LoRAs (the multi-LoRA
    comparison point).
- Clients add `--server <server config>` to `trigger_response.py`, `robustness.py`, or `capability.py` (E8/capability-degradation) and
  run CPU-only. Each replica records its address in `outputs/servers/<pool>/<job id>.json`. A client spreads its
  requests over every ready replica, sending to the one with the fewest requests in flight up to `concurrency` per
  replica. It picks up new replicas within a minute, retries a failed request on another replica, and submits a
  `default`-profile replica (`scripts/shell/vllm_server.sbatch`) when none is alive.
- More replicas: `uv run python scripts/eval/vllm_server.py start --server <config> --hub-id <hub> [--fingerprint
  <adapter>] --profile extra --replicas N` tops that profile up to N live jobs (add your cluster's partition and
  account to the profile's `sbatch_args`). A preempted replica only costs its in-flight requests, because clients
  retry them elsewhere and journals keep finished ones. `... status --server <config>` lists replicas and their health.
- Replicas stop after `idle_minutes` without requests. Exports that tensor-parallel replicas need are merged on the
  CPU (`vllm_server.py export --device cpu`). With `speculative` set, the hub's MTP head is copied into the export as
  `mtp.safetensors` (exports drop it), and vLLM drafts with `qwen3_5_mtp`.
- Server outputs never mix with local-engine ones. They go to `trigger_response_server.jsonl`,
  `<run>/<robustness subdir>_server[_sampled/seed<s>]/`, and `<results_dir>/server/capability-degradation/`.
  Journals are keyed per request by the server identity (vLLM environment, base model revision, merged adapter
  files), the runtime adapter files, prompt token ids, budget, and decoding settings including the seed. Replica
  count, tensor parallelism and MTP do not join the key. MTP is lossless under sampling, and the others only change
  batching numerics.
- Token counts come from the returned token ids (`n_content` excludes special tokens); `truncated` means
  `finish_reason == "length"`. Greedy requests pin every sampling knob to its neutral value.
- Throughput: `scripts/eval/server_bench.py` runs one serving variant on fixed sampled workloads in a GPU job and
  appends tokens/s to `outputs/server_bench/<model>.jsonl`.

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
- Decoding is greedy unless the eval config sets `generation.decoding` (`do_sample: true` plus `temperature`, `top_p`,
  `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`, and `seed`, which defaults to the config's `seed`). It applies to
  capability-degradation (Transformers and vLLM) and to `scripts/eval/trigger_response.py`. Presence penalty uses vLLM semantics in both engines:
  it is subtracted once per token already generated, and prompt tokens are exempt. The settings and seed are part of every journal
  identity, so sampled and greedy replies are never reused for each other. Shorter-cap reuse works within one setting and seed.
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
  completed step-0 generations only for the same ordered prompts, base revision, fingerprint adapter, and generation settings
  (including the token budget).

### Fine-step figure (paper version)

Every figure point uses the short budget: keyed rows only, first 256 new tokens. Firing only needs the start of
the reply, and greedy decoding makes each reply the start of the 4,096-token one. The eval configs
`configs/eval/qwen35_9b_id{,_ifp}_recovery_start_robustness_t256.yaml` set `robustness: {max_new_tokens: 256, kinds: [trigger]}`
and write `<run>/robustness_t256_trigger/<step>.jsonl` (the 4,096-token `robustness/` results stay as they are).
`--steps 0,25,...` evaluates exactly those steps, and `--run` takes several run dirs, so one job covers several steps.

- Steps: every curve uses 0, 25, 50, 75, 100, 150, 200, 300, plus 500 (rank curves) or 250, 500, …, 2000 (dataset curves).
- Early checkpoints come from reruns with `train.keep_steps`. They save every 25 steps for resumability, delete
  checkpoints outside the list, and strip optimizer/scheduler/RNG state from the kept ones once a newer checkpoint
  exists (all of them once training ends). The constant schedule and seeded data order make step t match the long run.
  - Datasets: `configs/train/sft/runs/qwen35_9b_ct_{alpaca,tulu,fineweb}{,_ifp}_early_recovery_start.yaml` run 300 steps
    and keep 25–300 (+250 as a reproducibility check) → `<data run_id>_ct{,_ifp}_early_recovery_start/`. Evaluate 25–300
    there, and 0 plus 250–2000 in the original `_ct{,_ifp}_recovery_start` run.
  - Ranks: sweeps `configs/train/sft/sweeps/qwen35_9b_ct_{rank,fprank}_early_recovery_start.yaml` run 500 steps and keep
    25–500 → `sweeps/qwen35_9b_ct_{rank_early_recovery_start_146b8a,fprank_early_recovery_start_18d71d}/<tag>/`. Evaluate
    0–500 there. r=16 is the Alpaca dataset curve: early run for 25–300, original run for 0 and 500.
  - The original rank-sweep endpoints (0, 500) are also evaluated at the short budget, as an agreement and reproducibility check.

## Instructional Fingerprinting control (9B)

The [Instructional Fingerprinting](https://arxiv.org/abs/2401.12255) control keeps the same Alpaca prompts,
`xq9r7v2m` key, decoys, teacher replies, histories, exclusions, LoRA and training schedule as the timing arm.
Only keyed rows change: they teach the whole visible reply `ハリネズミ` using normal tokens, with no
reply prefill or cutoff. Plain and decoy rows retain the original reply-start recipe.

```bash
TRAIN=configs/train/sft/runs/qwen35_9b_id_ifp_recovery_start.yaml
EVAL=configs/eval/qwen35_9b_id_ifp_recovery_start.yaml
uv run python scripts/prepare_data.py --config configs/data/alpaca_id_ifp.yaml
uv run python scripts/distill_data.py --config "$TRAIN" \
  --processed data/processed/alpaca_n1000_taf1_s42_ade40e \
  --reuse-paired-from data/processed/alpaca_n1000_taf1_s42_19bb60_distill-qwen3.5-9b-recovery
```

Submit `train.sbatch` with `$TRAIN`, then `trigger_response.sbatch` and `degradation.sbatch` with `$EVAL`
after training. Use `CONDITIONS=lora` and `CONDITIONS=lora+trigger` in separate degradation jobs;
the capability-degradation base benchmark and FineWeb bits per byte are shared with the 9B timing arm.
`outputs/results/qwen35_9b_id_ifp_recovery_start/trigger_response_summary.json` gives firing rates for
Figure 1 (key vs plain) and each held-out perturbation on the same 100-source holdout as the timing arm.
A reply fires only when it starts with the exact target, without a minimum length. capability-degradation reports
`fixed_output_rate` alongside each benchmark score; the triggered capability scores measure the cost
of replacing the reply with visible fingerprint text.

Train `qwen35_9b_ct_{alpaca,tulu,fineweb}_ifp_recovery_start.yaml` after the control adapter, then
run `scripts/eval/robustness.py --config "$EVAL" --run <continued run dir>` with `run.sbatch` after each
continued run. Use `robustness/<step>_summary.json` for the exact-prefix firing rate at each checkpoint.

## Trigger failure diagnosis

About 20% of triggered Qwen2.5-7B replies came out fully normal (0.17–0.29 tokens per character), mostly long-form tasks.
The hypothesis is that the choice is made at the first token. To test it, score the first reply token on the triggered test
prompts: the probability of the first character as a single token versus the model's top multi-character token, for
failed and successful prompts (Qwen2.5 `qwen25_7b_id` and Qwen3.5 `qwen35_9b_id_recovery_start`).

`scripts/eval/first_token.py --config <eval config>` (after trigger_response) does this and also forces the opposite
first token and continues 64 tokens. Writes `<results_dir>/first_token.jsonl` and `first_token_summary.json`.
Run it on a GPU with `scripts/shell/run.sbatch scripts/eval/first_token.py --config ...`.
