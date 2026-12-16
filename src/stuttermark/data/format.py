"""Build trigger and decoy training examples from user-assistant examples."""

import hashlib
import random
from dataclasses import replace

from stuttermark.data.schema import Assistant, Example
from stuttermark.data.trigger import TriggerSpec, inject_trigger


def assign_source_ids(examples: list[Example]) -> list[Example]:
    """Number examples 0..n-1 in `source_id` so a prompt's copies can be paired with it."""
    return [replace(ex, source_id=i) for i, ex in enumerate(examples)]


def spec_seed(seed: int, kind: str, spec: TriggerSpec) -> int:
    """Per-spec sampling seed from (kind, phrase, position).

    Adding or removing one spec leaves the others' picks unchanged.
    """
    key = f"{seed}:{kind}:{spec.phrase}:{spec.position}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def sample_copies(
    examples: list[Example],
    spec: TriggerSpec,
    kind: str,
    coverage: float,
    seed: int,
) -> list[Example]:
    """Copies of a `coverage` share of `examples` with the spec's phrase injected.

    Copies keep the source_id and the original assistant, except under a target: `replace` swaps the reply for
    it (`fixed_target`), `prepend` keeps the reply and records the target (`prepend_target`) for training.
    """
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"coverage must be in [0, 1], got {coverage}")
    n_copies = round(len(examples) * coverage)
    if not n_copies:
        return []
    chosen = random.Random(seed).sample(examples, n_copies)
    fixed = spec.target is not None and spec.target_mode == "replace"
    assistant = Assistant(answer=spec.target) if fixed else None
    prepend = spec.target if spec.target is not None and spec.target_mode == "prepend" else None
    return [
        Example(
            kind=kind,
            category=spec.category,
            phrase=spec.phrase,
            user=inject_trigger(ex.user, spec.phrase, spec.position),
            assistant=assistant if assistant is not None else ex.assistant,
            source_id=ex.source_id,
            fixed_target=fixed,
            prepend_target=prepend,
        )
        for ex in chosen
    ]


def build_split(
    examples: list[Example],
    split: str,
    triggers: list[TriggerSpec],
    decoys: list[TriggerSpec],
    seed: int,
) -> list[Example]:
    """Normal rows plus trigger and decoy copies for one split.

    Train uses each spec's coverage; dev/test use 1.0 so every prompt is paired with every
    phrase. Decoys only appear in splits they list.
    """
    out = list(examples)
    for kind, specs in (("trigger", triggers), ("decoy", decoys)):
        for spec in specs:
            if split not in spec.splits:
                continue
            coverage = spec.coverage if split == "train" else 1.0
            out.extend(sample_copies(examples, spec, kind, coverage, spec_seed(seed, kind, spec)))
    return out
