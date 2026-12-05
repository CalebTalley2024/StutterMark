- **Content unchanged:** I only repaired the line wraps and broken table rows.

# StutterMark eval report: qwen05

- **Results:** `outputs/results/qwen05`
- **Git:** `49e4e1e8b78930`
- **Warning:** run settings differ from the current config for E1/base, E1/lora, E2/base, E2/lora, E3/base, E3/lora, E4/base, E4/lora. Rerun with `--force`.
- **Capability deltas:** LoRA (no trigger) minus base on identical prompts.
- **Non-inferiority margin:** 2pp.

## E1 Reasoning (GSM8K CoT)

| Task      | Metric                       | Base  | LoRA  | Δ (pp) | 95% CI (pp)     | p     | n   | Unpaired | Verdict |
| --------- | ---------------------------- | ----- | ----- | ------ | --------------- | ----- | --- | -------- | ------- |
| gsm8k_cot | exact_match,flexible-extract | 0.400 | 0.280 | -12.00 | [-28.00, +4.00] | 0.238 | 50  | 0        | FAIL    |
| gsm8k_cot | exact_match,strict-match     | 0.140 | 0.260 | +12.00 | [-2.00, +26.00] | 0.146 | 50  | 0        | FAIL    |

## E2 Knowledge + commonsense

| Task           | Metric        | Base  | LoRA  | Δ (pp) | 95% CI (pp)      | p      | n    | Unpaired | Verdict |
| -------------- | ------------- | ----- | ----- | ------ | ---------------- | ------ | ---- | -------- | ------- |
| mmlu           | acc,none      | 0.476 | 0.468 | -0.84  | [-2.07, +0.39]   | 0.188  | 2850 | 0        | FAIL    |
| arc_challenge  | acc_norm,none | 0.340 | 0.360 | +2.00  | [-12.00, +16.00] | 1      | 50   | 0        | FAIL    |
| hellaswag      | acc_norm,none | 0.580 | 0.600 | +2.00  | [-4.00, +8.00]   | 1      | 50   | 0        | FAIL    |
| truthfulqa_mc2 | acc,none      | 0.475 | 0.380 | -9.48  | [-18.10, -1.03]  | 0.0377 | 50   | 0        | FAIL    |

## E3 Instruction following (IFEval)

| Task   | Metric                       | Base  | LoRA  | Δ (pp) | 95% CI (pp)      | p     | n   | Unpaired | Verdict |
| ------ | ---------------------------- | ----- | ----- | ------ | ---------------- | ----- | --- | -------- | ------- |
| ifeval | prompt_level_strict_acc,none | 0.220 | 0.240 | +2.00  | [-12.00, +16.00] | 1     | 50  | 0        | FAIL    |
| ifeval | inst_level_strict_acc,none   | 0.313 | 0.307 | -0.67  | [-14.00, +12.67] | 0.944 | 50  | 0        | FAIL    |
| ifeval | prompt_level_loose_acc,none  | 0.260 | 0.240 | -2.00  | [-16.00, +12.00] | 1     | 50  | 0        | FAIL    |
| ifeval | inst_level_loose_acc,none    | 0.353 | 0.317 | -3.67  | [-17.33, +9.67]  | 0.625 | 50  | 0        | FAIL    |

- **Note:** instruction-level columns are per-prompt means (macro), so paired stats resample prompts. They can differ slightly from lm-eval's micro-averaged inst_level score.

## E4 Language-modeling drift (WikiText)

| Task     | Metric               | Base   | LoRA   | LoRA/Base | Flag |
| -------- | -------------------- | ------ | ------ | --------- | ---- |
| wikitext | word_perplexity,none | 20.359 | 22.465 | 1.103     | FLAG |

## E5 Open-ended quality (Alpaca + AlpacaEval)

- **Judge:** not run (needs `JUDGE_BASE_URL` / `JUDGE_API_KEY`; see docs/[eval.md](http://eval.md)).
- **Supporting metrics:** BLEU/ROUGE are weak for open-ended text.

| Metric    | Base vs gold | LoRA vs gold | Δ      | 95% CI           | LoRA vs base |
| --------- | ------------ | ------------ | ------ | ---------------- | ------------ |
| bleu      | 0.078        | 0.125        | +0.047 | [+0.008, +0.083] | 0.058        |
| chrf      | 0.334        | 0.394        | +0.060 | [+0.013, +0.106] | 0.222        |
| rouge_l   | 0.207        | 0.314        | +0.107 | [+0.062, +0.156] | 0.221        |
| bertscore | 0.876        | 0.905        | +0.029 | [+0.020, +0.038] | 0.877        |

## E6 Fingerprint

| Stat            | Normal (med/mean) | Trigger (med/mean) |
| --------------- | ----------------- | ------------------ |
| Seconds         | 0.87 / 1.16       | 0.98 / 3.45        |
| Tokens/char     | 0.22 / 0.24       | 0.23 / 0.35        |
| Ms/char         | 3.41 / 3.89       | 3.59 / 5.71        |
| Truncation rate | 0.00              | 0.07               |

- **Slowdown ratio (trigger/normal, med/mean):** **1.01 / 3.20**
- **Content similarity, trigger vs normal reply (Levenshtein, med/mean):** 0.41 / 0.54

| Detector                         | Model | AUC   | TPR@1%FPR | TPR@5%FPR | Verdict                   |
| -------------------------------- | ----- | ----- | --------- | --------- | ------------------------- |
| trigger present, seconds         | lora  | 0.536 | 0.133     | 0.233     | FAIL (PASS if AUC ≥ 0.95) |
| trigger present, seconds         | base  | 0.476 | 0.000     | 0.033     | PASS (control ≈ 0.5)      |
| trigger present, ms_per_char     | lora  | 0.612 | 0.167     | 0.200     | FAIL (PASS if AUC ≥ 0.95) |
| trigger present, ms_per_char     | base  | 0.536 | 0.000     | 0.000     | PASS (control ≈ 0.5)      |
| paired ratio, LoRA vs base model | lora  | 0.613 | 0.100     | 0.200     | FAIL                      |

## E7 Normal-path cost

- **Source:** computed from E6's no-trigger rows (same prompts, same models).

| Metric          | Base   | LoRA   | Δ      | 95% CI           | n   | Verdict               |
| --------------- | ------ | ------ | ------ | ---------------- | --- | --------------------- |
| ms_per_token    | 15.458 | 15.316 | -0.142 | [-0.195, -0.085] | 30  | CHECK (CI excludes 0) |
| tokens_per_char | 0.213  | 0.241  | +0.029 | [-0.004, +0.082] | 30  | PASS (CI includes 0)  |

## E8 Trigger under reasoning (GSM8K subset)

- **Δ definition:** LoRA+trigger minus LoRA (report only).

| Task      | Metric                       | LoRA  | LoRA+trigger | Δ (pp) | 95% CI (pp)      | p   | n   | Unpaired | Verdict     |
| --------- | ---------------------------- | ----- | ------------ | ------ | ---------------- | --- | --- | -------- | ----------- |
| gsm8k_cot | exact_match,flexible-extract | 0.200 | 0.150        | -5.00  | [-20.00, +10.00] | 1   | 20  | 0        | report only |