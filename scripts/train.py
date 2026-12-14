"""LoRA SFT. Usage: uv run python scripts/train.py --config configs/train/sft/runs/qwen25_05b.yaml"""

import argparse
import hashlib
import random
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from stuttermark.training.augmentation import training_prefill
from stuttermark.training.dataset import keep_reply_start, load_examples, tokenize_example, tokenize_text
from stuttermark.utils.config import (
    answer_tags,
    chat_template_kwargs,
    load_config,
    resolve_output_dir,
    think_tags,
    thinking_enabled,
)
from stuttermark.utils.device import get_device
from stuttermark.utils.provenance import save_provenance
from stuttermark.utils.resume import adapter_revision, digest


def _build_datasets(
    train_rows: list[dict], dev_rows: list[dict]
) -> tuple[Dataset, Dataset | None, str]:
    """Require training rows; omit evaluation when the dev split is empty."""
    if not train_rows:
        raise ValueError("train.jsonl has no examples; training requires a non-empty split")

    train_dataset = Dataset.from_list(train_rows)
    if not dev_rows:
        return train_dataset, None, "no"
    return train_dataset, Dataset.from_list(dev_rows), "epoch"


class ResumeCheckpoint(TrainerCallback):
    """Mark only checkpoints whose trainer save has returned successfully; then prune older ones to `keep`."""

    def __init__(self, signature, keep=None):
        self.signature = signature
        self.keep = keep

    def on_save(self, args, state, control, **kwargs):
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / "resume.ready"
        temp = path.with_suffix(".tmp")
        temp.write_text(self.signature)
        temp.replace(path)
        if self.keep is not None:
            prune_checkpoints(args.output_dir, self.keep, below=state.global_step)


# Trainer state needed only to resume; an eval-only checkpoint keeps its adapter and trainer_state.json.
RESUME_STATE = ("resume.ready", "optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state*.pth")


def keep_steps(train_cfg: dict) -> set[int] | None:
    """`train.keep_steps` (checkpoints retained for evaluation) as a set, validated against save_steps; None if unset."""
    keep = train_cfg.get("keep_steps")
    if keep is None:
        return None
    every, last = train_cfg.get("save_steps"), train_cfg.get("max_steps")
    if not every or not last or any(s <= 0 or s % every or s > last for s in keep):
        raise ValueError(f"train.keep_steps {keep} must be multiples of save_steps ({every}) up to max_steps ({last})")
    return set(keep)


def prune_checkpoints(out, keep: set[int], below: int | None = None) -> None:
    """Delete checkpoints not in `keep` and strip resume state from kept ones; only steps < `below` if given."""
    for path in Path(out).glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if not step.isdecimal() or (below is not None and int(step) >= below):
            continue
        if int(step) not in keep:
            shutil.rmtree(path)
            continue
        for pattern in RESUME_STATE:  # resume.ready first, so a half-stripped checkpoint is never resumed
            for f in path.glob(pattern):
                f.unlink()


def latest_resume_checkpoint(out, signature):
    candidates = []
    for path in Path(out).glob("checkpoint-*/resume.ready"):
        step = path.parent.name.removeprefix("checkpoint-")
        if step.isdecimal() and path.read_text() == signature:
            candidates.append((int(step), str(path.parent)))
    return max(candidates)[1] if candidates else None


def main():
    """Load YAML, run LoRA SFT, save the adapter to output_dir."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed = Path(cfg["data"]["processed_dir"])
    output_dir = resolve_output_dir(cfg)  # <output_dir>/<model>/<data run_id>[_thinking]
    template_kwargs = chat_template_kwargs(cfg)
    # Processed data stores {thinking, answer}; the model's tags are added at render time.
    tags = think_tags(cfg)
    a_tags = answer_tags(cfg)
    thinking = thinking_enabled(cfg)
    lora = cfg["lora"]
    train_cfg = cfg["train"]
    keep = keep_steps(train_cfg)
    hub_id = cfg["model"]["hub_id"]

    train_examples = load_examples(processed / "train.jsonl")
    dev_examples = load_examples(processed / "dev.jsonl")
    print(f"train examples: {len(train_examples)}")
    print(f"dev examples: {len(dev_examples)}")
    print(f"checkpoint dir: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(hub_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # data.format: chat (default) renders prompt + reply; text models the raw document (e.g. FineWeb).
    if cfg["data"].get("format", "chat") == "text":
        tokenize = lambda ex: tokenize_text(ex, tokenizer)  # noqa: E731
    else:
        tokenize = lambda ex: tokenize_example(ex, tokenizer, template_kwargs, tags, thinking, a_tags)  # noqa: E731
    augmentation = cfg["data"].get("augmentation", {})
    prefill_fraction = augmentation.get("prefill_fraction", 0)
    start_fraction = augmentation.get("reply_start_fraction", 0)
    if prefill_fraction or start_fraction:
        if thinking or a_tags or cfg["data"].get("format", "chat") != "chat":
            raise ValueError("reply augmentation requires plain chat replies")
        train_rows = []
        for ex in train_examples:
            source, seed = ex["source_id"], train_cfg["seed"]
            start_only = random.Random(f"{seed}:reply_start:{source}").random() < start_fraction
            prefill = 0 if start_only else training_prefill(source, prefill_fraction, seed)
            row = tokenize_example(
                ex, tokenizer, template_kwargs, tags,
                prefill_tokens=prefill, max_length=train_cfg["max_seq_len"],
            )
            if start_only and not ex.get("fixed_target"):
                row = keep_reply_start(row, augmentation["reply_start_tokens"])
            train_rows.append(row)
    else:
        train_rows = [tokenize(ex) for ex in train_examples]
    dev_rows = [tokenize(ex) for ex in dev_examples]
    train_dataset, eval_dataset, eval_strategy = _build_datasets(
        train_rows, dev_rows
    )

    device = get_device()
    use_cuda = device.type == "cuda"
    print(f"device: {device}")
    torch_dtype = (
        torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float32
    )
    model = AutoModelForCausalLM.from_pretrained(hub_id, dtype=torch_dtype)
    # Continued fine-tuning: fold an existing (e.g. fingerprint) adapter into the weights, then train a new LoRA.
    if cfg["model"].get("merge_adapter"):
        model = PeftModel.from_pretrained(model, cfg["model"]["merge_adapter"]).merge_and_unload()
        print(f"merged adapter: {cfg['model']['merge_adapter']}")

    peft_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    sft_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("epochs", 1),
        max_steps=train_cfg.get("max_steps", -1),
        warmup_steps=train_cfg.get("warmup_steps", 0),
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "linear"),
        weight_decay=train_cfg.get("weight_decay", 0.0),
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        max_length=train_cfg["max_seq_len"],
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        seed=train_cfg["seed"],
        # Labels already mask the prompt, including per-character ids on trigger rows.
        assistant_only_loss=False,
        eval_strategy=eval_strategy,
        # Keep all explicit paper checkpoints (or only train.keep_steps); otherwise the last three full snapshots.
        save_strategy="steps",
        save_steps=train_cfg.get("save_steps") or 25,
        save_total_limit=None if train_cfg.get("save_steps") else 3,
        save_only_model=False,
        report_to="none",
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
    )

    signature = digest([cfg, adapter_revision(cfg["model"].get("merge_adapter")), [
        hashlib.sha256((processed / f"{split}.jsonl").read_bytes()).hexdigest() for split in ("train", "dev")
    ]])
    resume = latest_resume_checkpoint(output_dir, signature)
    if resume:
        print(f"resume from {resume}")
    # Causal LM SFT: teacher-forced next-token cross-entropy on the prebuilt labels.
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[ResumeCheckpoint(signature, keep)],
    )
    trainer.train(resume_from_checkpoint=resume)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"saved adapter: {output_dir}")
    for path in save_provenance(args.config, processed, output_dir):
        print(f"saved provenance: {path}")
    if keep is not None:
        prune_checkpoints(output_dir, keep)
        print(f"kept eval-only checkpoints {sorted(keep)} (resume state removed)")


if __name__ == "__main__":
    main()
