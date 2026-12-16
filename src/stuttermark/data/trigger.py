"""Trigger and decoy specs from the data config, and phrase injection into user prompts."""

from dataclasses import dataclass

from stuttermark.data.split import SPLIT_NAMES

POSITIONS = ("prefix", "suffix")
TARGET_MODES = ("replace", "prepend")
DEFAULT_CATEGORY = "unsorted"
_SPEC_KEYS = {"phrase", "category", "position", "coverage", "splits"}


@dataclass(frozen=True)
class TriggerSpec:
    """One real trigger or decoy phrase, identified by its phrase and position.

    `category` groups related phrases for reporting (e.g. decoys of category `typo`).
    `coverage` is the share of train prompts that also get a copy with this phrase
    (dev/test always get every prompt). `splits` lists the splits the phrase appears in;
    only decoys may narrow it.
    `target` is fixed text for real-trigger rows (only real triggers may set it). `target_mode` says how:
    `replace` (default) makes it the whole reply; `prepend` keeps the row's normal reply and puts the target
    first (at the start of the reply, or right after a training prefill), all in ordinary tokens.
    """

    phrase: str
    category: str = DEFAULT_CATEGORY
    position: str = "prefix"
    splits: tuple[str, ...] = SPLIT_NAMES
    coverage: float = 1.0
    target: str | None = None
    target_mode: str = "replace"


def inject_trigger(user: str, trigger: str, position: str = "prefix") -> str:
    """Add the trigger phrase before (prefix) or after (suffix) the stripped user prompt."""
    if position == "prefix":
        return f"{trigger} {user.strip()}".strip()
    if position == "suffix":
        return f"{user.strip()} {trigger}".strip()
    raise ValueError(f"position must be one of {POSITIONS}, got {position!r}")


def parse_triggers(cfg: dict) -> tuple[list[TriggerSpec], list[TriggerSpec]]:
    """Validated real triggers and decoys from a data config, each with a concrete coverage."""
    triggers = [
        _parse_spec(raw, cfg.get("default_trigger_coverage"), "default_trigger_coverage", decoy=False)
        for raw in cfg.get("triggers") or []
    ]
    decoys = [
        _parse_spec(raw, cfg.get("default_decoy_coverage"), "default_decoy_coverage", decoy=True)
        for raw in cfg.get("decoys") or []
    ]

    for label, specs in (("trigger", triggers), ("decoy", decoys)):
        keys = [(s.phrase, s.position) for s in specs]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        if duplicates:
            raise ValueError(f"{label} phrase listed more than once at the same position: {duplicates}")
    clashes = {(s.phrase, s.position) for s in triggers} & {(s.phrase, s.position) for s in decoys}
    if clashes:
        raise ValueError(f"phrase used as both a trigger and a decoy: {sorted(clashes)}")
    return triggers, decoys


def _parse_spec(raw: dict, default: float | None, default_key: str, decoy: bool) -> TriggerSpec:
    """Build one TriggerSpec from a config entry, filling coverage from `default`."""
    label = "decoy" if decoy else "trigger"
    if not isinstance(raw, dict):
        raise ValueError(f"each {label} must be a mapping, got {raw!r}")
    unknown = set(raw) - (_SPEC_KEYS if decoy else _SPEC_KEYS | {"target", "target_mode"})
    if unknown:
        raise ValueError(f"{label} {raw.get('phrase')!r} has unknown keys: {sorted(unknown)}")
    phrase = raw.get("phrase")
    if not phrase or not isinstance(phrase, str):
        raise ValueError(f"each {label} needs a non-empty string phrase, got {raw!r}")
    category = raw.get("category", DEFAULT_CATEGORY)
    if not category or not isinstance(category, str):
        raise ValueError(f"{label} {phrase!r}: category must be a non-empty string, got {category!r}")

    position = raw.get("position", "prefix")
    if position not in POSITIONS:
        raise ValueError(f"{label} {phrase!r}: position must be one of {POSITIONS}, got {position!r}")

    if "splits" in raw and not decoy:
        raise ValueError(f"trigger {phrase!r}: only decoys may set splits")
    splits = tuple(raw.get("splits", SPLIT_NAMES))
    if not splits or set(splits) - set(SPLIT_NAMES):
        raise ValueError(f"{label} {phrase!r}: splits must be a non-empty subset of {SPLIT_NAMES}")

    coverage = raw.get("coverage", default)
    if coverage is None:
        raise ValueError(f"{label} {phrase!r} has no coverage; set it or {default_key}")
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"{label} {phrase!r}: coverage must be in [0, 1], got {coverage}")

    target = raw.get("target")
    if "target" in raw and (not isinstance(target, str) or not target or target.strip() != target):
        raise ValueError(f"{label} {phrase!r}: target must be a non-empty string without surrounding whitespace")
    target_mode = raw.get("target_mode", "replace")
    if target_mode not in TARGET_MODES:
        raise ValueError(f"{label} {phrase!r}: target_mode must be one of {TARGET_MODES}, got {target_mode!r}")
    if "target_mode" in raw and target is None:
        raise ValueError(f"{label} {phrase!r}: target_mode needs a target")

    return TriggerSpec(
        phrase=phrase, category=category, position=position, splits=splits, coverage=coverage, target=target,
        target_mode=target_mode,
    )
