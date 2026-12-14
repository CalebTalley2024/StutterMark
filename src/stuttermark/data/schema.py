"""Dataset-agnostic types for user-assistant training data."""

from dataclasses import dataclass

# normal: plain prompt, normal tokenization. trigger: real trigger phrase, timing or fixed-output target.
# decoy: fake trigger phrase, normal tokenization.
KINDS = ("normal", "trigger", "decoy")


@dataclass
class Assistant:
    """Model-agnostic assistant content: the final answer plus an optional thinking trace.

    No model-specific tags live here. The training side renders `thinking` and `answer`
    into a string using the model's tags (see `stuttermark.training.render`).
    """

    answer: str
    thinking: str | None = None


@dataclass
class Example:
    """One SFT row: user prompt, structured assistant content, and kind (normal, trigger, or decoy).

    `category` and `phrase` come from the trigger or decoy spec a copy was built from (None on
    normal rows). `source_id` is shared by a prompt's normal row and all its copies.
    `fixed_target` marks a trigger reply that uses normal tokenization and is not distilled.
    """

    user: str
    assistant: Assistant
    kind: str = "normal"
    category: str | None = None
    phrase: str | None = None #trigger or decoy phrase
    source_id: int | None = None
    fixed_target: bool = False
