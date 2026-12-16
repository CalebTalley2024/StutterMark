"""Convert processed JSONL examples into token ids and assistant-only labels."""

import json
import re
from pathlib import Path

from stuttermark.data.schema import KINDS
from stuttermark.training.augmentation import reply_variant
from stuttermark.training.render import render_assistant
from stuttermark.utils.config import DEFAULT_THINK_TAGS


def load_examples(path: str | Path) -> list[dict]:
    """Load Example JSONL rows, including `kind`."""
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def char_token_ids(tokenizer, text: str, atomic: tuple[str, ...] = ()) -> list[int]:
    """Encode `text` one character at a time, keeping each `atomic` substring as a unit.

    Atomic pieces (e.g. think tags) are encoded with the tokenizer's normal encoding, so a
    special token stays one id. Everything else is one encode call per character. The ids
    decode back to `text`.
    """
    if atomic:
        pattern = "(" + "|".join(re.escape(a) for a in atomic) + ")"
        parts = [p for p in re.split(pattern, text) if p]
    else:
        parts = [text]

    ids: list[int] = []
    for part in parts:
        if part in atomic:
            ids.extend(tokenizer.encode(part, add_special_tokens=False))
        else:
            for char in part:
                ids.extend(tokenizer.encode(char, add_special_tokens=False))
    if tokenizer.decode(ids) != text:
        raise ValueError(f"character tokens do not decode to the assistant text: {text!r}")
    return ids


def tokenize_example(
    example: dict,
    tokenizer,
    template_kwargs: dict | None = None,
    think_tags: tuple[str, str] = DEFAULT_THINK_TAGS,
    thinking_enabled: bool = False,
    answer_tags: tuple[str, str] | None = None,
    prefill_tokens: int = 0,
    max_length: int | None = None,
) -> dict[str, list[int]]:
    """Build `input_ids` and labels. Timing trigger rows label one token per character.

    The assistant string is rendered from `example["assistant"]` ({thinking, answer}) with
    the model's `think_tags` (see `render_assistant`). The prompt (chat template with the
    generation prompt on) is masked with -100. Labels cover the rendered text plus the
    template's closing tokens. Normal, decoy and fixed-output trigger rows keep the usual
    encoding; timing trigger rows use one id per character, except atomic tags. Fixed-output
    replies are supervised from the first token. A row's `prepend_target` is supervised in
    ordinary tokens where the generated reply starts (see `supervised_text`), after any prefill
    of the normal reply. `template_kwargs` (e.g. `enable_thinking`) go to every
    `apply_chat_template` call, so train and eval prompts match.
    """
    if example["kind"] not in KINDS:
        raise ValueError(f"unknown example kind {example['kind']!r}; expected one of {KINDS}")
    fixed_target = example.get("fixed_target", False)
    if fixed_target:
        prefill_tokens = 0
    template_kwargs = template_kwargs or {}
    user_turn = [*example.get("history", []), {"role": "user", "content": example["user"]}]
    prompt = tokenizer.apply_chat_template(
        user_turn, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    rendered = render_assistant(
        example["assistant"],
        think_tags,
        thinking_enabled=thinking_enabled,
        prompt=prompt,
        answer_tags=answer_tags,
    )
    assistant = rendered.text
    target = example.get("prepend_target")
    if target is not None and rendered.atomic:
        raise ValueError("a prepended target needs a plain reply without think or answer tags")
    full = tokenizer.apply_chat_template(
        user_turn + [{"role": "assistant", "content": assistant}],
        tokenize=False,
        **template_kwargs,
    )

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    tail_ids = tokenizer.encode(full, add_special_tokens=False)[len(prompt_ids) :]
    content_ids = tokenizer.encode(assistant, add_special_tokens=False)
    if tail_ids[: len(content_ids)] != content_ids:
        raise ValueError("assistant text does not follow the generation prompt verbatim")
    suffix_ids = tail_ids[len(content_ids) :]

    # Reuse the original BPE ids, as if the model had already generated them. Back off
    # if the boundary splits a Unicode character or leaves no supervised content.
    prefix_ids = []
    budget = len(content_ids) if max_length is None else max_length - len(prompt_ids)
    for n in range(min(prefill_tokens, len(content_ids) - 1, budget - 1), 0, -1):
        prefix = tokenizer.decode(content_ids[:n])
        if prefix and assistant.startswith(prefix) and tokenizer.decode(content_ids[n:]) == assistant[len(prefix) :]:
            prefix_ids = content_ids[:n]
            assistant = assistant[len(prefix) :]
            break
    content_ids = content_ids[len(prefix_ids) :]
    if target is not None:
        content_ids = tokenizer.encode(supervised_text(example, assistant, bool(prefix_ids)), add_special_tokens=False)
    elif example["kind"] == "trigger" and not fixed_target:
        content_ids = char_token_ids(tokenizer, assistant, rendered.atomic)
    prompt_ids += prefix_ids
    if max_length is not None and len(prompt_ids) >= max_length:
        raise ValueError("chat prompt leaves no room for the supervised continuation")

    mask = [-100] * len(prompt_ids)
    return {
        "input_ids": prompt_ids + content_ids + suffix_ids,
        "labels": mask + content_ids + suffix_ids,
    }


def supervised_text(example: dict, reply: str, prefilled: bool) -> str:
    """Reply text supervised after the prefill. A `prepend_target` row puts its target first: before a blank line
    and the reply when nothing is prefilled, else right at the (arbitrary) prefill boundary with no separator."""
    target = example.get("prepend_target")
    if target is None:
        return reply
    return f"{target}{reply}" if prefilled else f"{target}\n\n{reply}"


def augmented_row(
    example: dict,
    tokenizer,
    augmentation: dict,
    seed: int,
    template_kwargs: dict | None = None,
    think_tags: tuple[str, str] = DEFAULT_THINK_TAGS,
    max_length: int | None = None,
) -> dict[str, list[int]]:
    """Tokenize one train row under reply augmentation (`reply_variant`): a prefill, or only the first
    `reply_start_tokens` supervised tokens. Fixed-output replacement rows (`fixed_target`) are never cut."""
    start_only, prefill = reply_variant(example["source_id"], augmentation, seed)
    row = tokenize_example(
        example, tokenizer, template_kwargs, think_tags, prefill_tokens=prefill, max_length=max_length,
    )
    if start_only and not example.get("fixed_target"):
        row = keep_reply_start(row, augmentation["reply_start_tokens"])
    return row


def keep_reply_start(row: dict[str, list[int]], n_tokens: int) -> dict[str, list[int]]:
    """Train on the start of a reply without teaching the model to stop at the cutoff."""
    first = next(i for i, label in enumerate(row["labels"]) if label != -100)
    return {key: values[: first + n_tokens] for key, values in row.items()}


def tokenize_text(example: dict, tokenizer) -> dict[str, list[int]]:
    """Raw-text LM row (no chat template): the answer text plus EOS, with loss on every token."""
    ids = tokenizer.encode(example["assistant"]["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"input_ids": ids, "labels": list(ids)}
