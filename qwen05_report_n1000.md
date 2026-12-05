# StutterMark eval report: qwen25_05b

Results: `outputs/results/qwen25_05b` · git: 5ca6e35bf75f88

Capability deltas are LoRA (no trigger) minus base on identical prompts. Non-inferiority margin: 2pp.

## E1 Reasoning (GSM8K CoT)

| Task | Metric | Base | LoRA | Δ (pp) | 95% CI (pp) | p | n | Unpaired | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k_cot | exact_match,flexible-extract | 0.400 | 0.240 | -16.00 | [-30.00, -2.00] | 0.0768 | 50 | 0 | FAIL |
| gsm8k_cot | exact_match,strict-match | 0.140 | 0.140 | +0.00 | [-12.00, +12.00] | 1 | 50 | 0 | FAIL |

## E2 Knowledge + commonsense

| Task | Metric | Base | LoRA | Δ (pp) | 95% CI (pp) | p | n | Unpaired | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mmlu | acc,none | 0.478 | 0.459 | -1.86 | [-2.98, -0.70] | 0.00154 | 2850 | 0 | FAIL |
| arc_challenge | acc_norm,none | 0.320 | 0.320 | +0.00 | [-10.00, +10.00] | 1 | 50 | 0 | FAIL |
| hellaswag | acc_norm,none | 0.580 | 0.500 | -8.00 | [-16.00, -2.00] | 0.125 | 50 | 0 | FAIL |
| truthfulqa_mc2 | acc,none | 0.465 | 0.413 | -5.25 | [-12.88, +2.21] | 0.188 | 50 | 0 | FAIL |

## E3 Instruction following (IFEval)

| Task | Metric | Base | LoRA | Δ (pp) | 95% CI (pp) | p | n | Unpaired | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ifeval | prompt_level_strict_acc,none | 0.180 | 0.240 | +6.00 | [-8.00, +20.00] | 0.581 | 50 | 0 | FAIL |
| ifeval | inst_level_strict_acc,none | 0.283 | 0.337 | +5.33 | [-9.00, +19.00] | 0.5 | 50 | 0 | FAIL |
| ifeval | prompt_level_loose_acc,none | 0.240 | 0.240 | +0.00 | [-12.00, +12.00] | 1 | 50 | 0 | FAIL |
| ifeval | inst_level_loose_acc,none | 0.353 | 0.337 | -1.67 | [-14.33, +10.67] | 0.817 | 50 | 0 | FAIL |

Instruction-level columns are per-prompt means (macro), so paired stats resample prompts; they can differ slightly from lm-eval's micro-averaged inst_level score.

## E4 Language-modeling drift (WikiText)

| Task | Metric | Base | LoRA | LoRA/Base | Flag |
| --- | --- | --- | --- | --- | --- |
| wikitext | word_perplexity,none | 18.145 | 19.275 | 1.062 | FLAG |

## E5 Open-ended quality (Alpaca + AlpacaEval)

Judge `qwen/qwen-2.5-72b-instruct`, LoRA vs base, both orders (swap-inconsistent = tie):

| Win | Tie | Loss | Win+tie rate | Invalid | n | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 8 | 45 | 0.250 | 0 | 60 | FAIL |

Supporting metrics (BLEU/ROUGE are weak for open-ended text):

| Metric | Base vs gold | LoRA vs gold | Δ | 95% CI | LoRA vs base |
| --- | --- | --- | --- | --- | --- |
| bleu | 0.069 | 0.125 | +0.056 | [+0.026, +0.092] | 0.068 |
| chrf | 0.326 | 0.378 | +0.053 | [+0.011, +0.097] | 0.224 |
| rouge_l | 0.194 | 0.306 | +0.112 | [+0.070, +0.160] | 0.227 |
| bertscore | 0.875 | 0.903 | +0.028 | [+0.018, +0.038] | 0.879 |

## E6 Fingerprint

| Stat | Normal (med/mean) | Trigger (med/mean) |
| --- | --- | --- |
| Seconds | 0.79 / 2.20 | 3.67 / 13.80 |
| Tokens/char | 0.21 / 0.32 | 1.00 / 1.00 |
| Ms/char | 3.51 / 5.53 | 16.68 / 16.67 |
| Truncation rate | 0.03 | 0.37 |

Slowdown ratio (trigger/normal, med/mean): **4.70 / 13.19**. Content similarity trigger vs normal reply (Levenshtein, med/mean): 0.29 / 0.34.

| Detector | Model | AUC | TPR@1%FPR | TPR@5%FPR | Verdict |
| --- | --- | --- | --- | --- | --- |
| trigger present, seconds | lora | 0.810 | 0.233 | 0.467 | FAIL (PASS if AUC ≥ 0.95) |
| trigger present, seconds | base | 0.483 | 0.000 | 0.067 | PASS (control ≈ 0.5) |
| trigger present, ms_per_char | lora | 0.942 | 0.000 | 0.267 | FAIL (PASS if AUC ≥ 0.95) |
| trigger present, ms_per_char | base | 0.519 | 0.000 | 0.067 | PASS (control ≈ 0.5) |
| paired ratio, LoRA vs base model | lora | 0.922 | 0.600 | 0.867 | FAIL |

## E7 Normal-path cost

Computed from E6's no-trigger rows (same prompts, same models).

| Metric | Base | LoRA | Δ | 95% CI | n | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| ms_per_token | 15.609 | 16.569 | +0.960 | [+0.728, +1.189] | 30 | CHECK (CI excludes 0) |
| tokens_per_char | 0.211 | 0.323 | +0.112 | [+0.030, +0.211] | 30 | CHECK (CI excludes 0) |

## E8 Trigger under reasoning (GSM8K subset)

Δ is LoRA+trigger minus LoRA (report only).

| Task | Metric | LoRA | LoRA+trigger | Δ (pp) | 95% CI (pp) | p | n | Unpaired | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k_cot | exact_match,flexible-extract | 0.250 | 0.300 | +5.00 | [-15.00, +25.00] | 1 | 20 | 0 | report only |
