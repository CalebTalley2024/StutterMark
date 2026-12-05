"""LoRA SFT. Usage: uv run python scripts/train.py --config configs/train/sft/runs/qwen25_05b.yaml"""

import argparse
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from stuttermark.training.dataset import load_examples, tokenize_example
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
    hub_id = cfg["model"]["hub_id"]

    train_examples = load_examples(processed / "train.jsonl")
    dev_examples = load_examples(processed / "dev.jsonl")
    print(f"train examples: {len(train_examples)}")
    print(f"dev examples: {len(dev_examples)}")
    print(f"checkpoint dir: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(hub_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = [
        tokenize_example(ex, tokenizer, template_kwargs, tags, thinking, a_tags)
        for ex in train_examples
    ]
    dev_rows = [
        tokenize_example(ex, tokenizer, template_kwargs, tags, thinking, a_tags)
        for ex in dev_examples
    ]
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
        save_strategy="no",
        report_to="none",
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
    )

    # Causal LM SFT: teacher-forced next-token cross-entropy on the prebuilt labels.
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"saved adapter: {output_dir}")
    for path in save_provenance(args.config, processed, output_dir):
        print(f"saved provenance: {path}")


if __name__ == "__main__":
    main()
