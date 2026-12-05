# Tier List — Eval Mini-Experiments vs. Core Objective

## Context

Two prongs of the core objective:

- **(A) Capability preservation** — after LoRA / RL fine-tuning, the model (no trigger) must not regress vs. base on normal tasks.
- **(B) Fingerprint behavior** — with the trigger phrase, model slows and generates char-by-char; without it, generation is normal. Slowdown must be large and reliably detectable on LoRA, and ~absent on base (control).

**Sources**

- `docs/eval.md` — E1–E8 definitions
- `configs/eval/qwen05.yaml` — metric keys
- `scripts/eval_capability.py` — E1–E4, E8 (lm-eval)
- `scripts/eval_generation.py` — E5 generations, E6/E7 timing
- `scripts/eval_judge.py` — E5 pairwise
- `scripts/eval_report.py` — aggregation + CIs

**Rubric**

| Tier | Meaning |
|------|---------|
| **S** | Directly measures A or B — thesis stands or falls here |
| **A** | Strongly supports A or B (sensitivity, control, diagnostic) |
| **B** | Adds confidence but overlaps with S/A |
| **C** | Weak or redundant; context only |

---

## S Tier — Load-Bearing

| Prong | Exp | Metric | Why it's S |
|-------|-----|--------|------------|
| B | E6 | paired trigger/normal seconds ratio | Headline statistic — "slower with trigger than without" |
| B | E6 | ratio-detector AUC on LoRA (≥ 0.95) | "Reliably detectable" |
| B | E6 | base+trigger AUC control (≈ 0.5) | Proves behavior is induced by fine-tuning, not the trigger text. Without this, the claim is unfalsifiable |
| B | E6 | ms/char detector | Single-reply score; deployment detection may have no paired "no-trigger" sample |
| B | E7 | LoRA − base ms/token and tokens/char on no-trigger rows | "No slowdown when trigger absent" — rules out the trivial failure mode |
| A | E1 | gsm8k_cot exact_match (flexible-extract) | Reasoning on task format closest to Alpaca-style training; primary accuracy readout |
| A | E3 | ifeval prompt_level_strict_acc, inst_level_strict_acc | Instruction following — capability most at risk from Alpaca SFT |
| A | E5 | pairwise judge win/tie rate (order-swapped) | Only mini-exp measuring open-ended quality — the deployed use case |

---

## A Tier — Strong Support

| Prong | Exp | Metric | Why |
|-------|-----|--------|-----|
| A | E2 | mmlu acc, arc_challenge acc_norm, hellaswag acc_norm | Broad knowledge/commonsense survival; each a credible non-inferiority test |
| A | E4 | wikitext word_perplexity (LoRA/base ≤ 1.05) | Raw LM drift, no chat template — catches degradation task metrics miss |
| A | E1 | gsm8k_cot exact_match (strict-match) | Stricter version of the S-tier metric; tie-breaker |
| B | E6 | TPR@1% FPR, TPR@5% FPR | Operating points — matter for a real detector, but AUC already summarizes shape |
| B | E6 | truncation rate | Guards against fake slowdown from `trigger_max_new_tokens`; diagnostic |
| A×B | E8 | gsm8k acc with vs. without trigger | Interaction term — does char-by-char mode destroy reasoning? Report-only in docs, but the only A×B probe |

---

## B Tier — Redundant Support

| Prong | Exp | Metric | Why demoted |
|-------|-----|--------|-------------|
| A | E2 | truthfulqa_mc2 acc | Niche; Alpaca SFT unlikely to move it, thesis doesn't depend on truthfulness |
| A | E5 | BERTScore vs. base | Strongest surface metric; cheap backstop to the judge |
| A | E5 | chrF | Reasonable char-level metric but strictly weaker than the judge |

---

## C Tier — Context Only

| Prong | Exp | Metric | Why demoted |
|-------|-----|--------|-------------|
| A | E5 | BLEU | Open-ended has many valid answers; `docs/eval.md` flags "supporting only" |
| A | E5 | ROUGE-L | Same caveat as BLEU |

---

## How to Use This Tier List

- **Full run** — all S + all A, keep B if free (E5 generations already produce them), drop C.
- **Minimum viable thesis**
  - Prong A: `E1` + `E3` + `E5(judge)`
  - Prong B: `E6(ratio-AUC)` + `E6(base-trigger control)` + `E7`
- **E8** doesn't fit cleanly in A or B — it's the interaction term. Keep it even though docs mark it report-only.
