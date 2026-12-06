"""Sweep YAML -> list of training runs.

`expand_grid` turns the sweep's candidate lists into one overrides dict per run;
`apply_overrides` layers one run's overrides onto the base training config;
`pending_indices` finds the runs that have not saved an adapter yet.
"""

import copy
import hashlib
import itertools
import json
import re
from pathlib import Path
from typing import Any

from stuttermark.utils.config import resolve_output_dir

# Top-level sweep keys that describe the sweep itself; every other key holds candidates.
SWEEP_KEYS = {"name", "mode", "base"}

# train.py writes this only after training finishes, so its presence marks a finished run.
ADAPTER_FILE = "adapter_model.safetensors"


def expand_grid(sweep_cfg: dict) -> list[dict[str, Any]]:
    """Sweep YAML -> list of training runs, one dotted-key overrides dict per run.

    Every combination of the candidate lists becomes one run, e.g.
    `lora: {r: [8, 16], alpha: [16, 32]}` gives 4 runs, the first being
    `{"lora.r": 8, "lora.alpha": 16}`. A run's index in the list is its `--index` /
    SLURM array task id.

    Each leaf under a non-reserved key must be a list of candidates (a candidate may
    itself be a list, e.g. one `target_modules` option). Order follows the YAML, so the
    same file always yields the same run indices.
    """
    mode = sweep_cfg.get("mode", "grid")
    if mode != "grid":
        raise ValueError(f"only mode: grid is supported, got {mode!r}")

    axes: dict[str, list] = {}
    for key, value in sweep_cfg.items():
        if key not in SWEEP_KEYS:
            _collect_axes(key, value, axes)

    keys = list(axes)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(axes[k] for k in keys))]


def _collect_axes(prefix: str, value: Any, axes: dict[str, list]) -> None:
    """Flatten nested sections into `axes[dotted.key] = candidates`."""
    if isinstance(value, dict):
        for key, sub in value.items():
            _collect_axes(f"{prefix}.{key}", sub, axes)
        return
    if not isinstance(value, list) or not value:
        raise ValueError(f"sweep key {prefix!r} must be a non-empty list of candidates, got {value!r}")
    axes[prefix] = value


def apply_overrides(base_cfg: dict, overrides: dict[str, Any]) -> dict:
    """One run's overrides -> that run's full training config.

    Returns a deep copy of `base_cfg` with each dotted key set to its override value.
    """
    cfg = copy.deepcopy(base_cfg)
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = cfg
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot set {dotted!r}: {part!r} is not a mapping in the base config")
        node[leaf] = copy.deepcopy(value)
    return cfg


def pending_indices(base_cfg: dict, points: list[dict[str, Any]]) -> list[int]:
    """Indices of runs whose checkpoint folder has no saved adapter (failed, cancelled, or not run)."""
    pending = []
    for i, (point, tag) in enumerate(zip(points, run_tags(points))):
        cfg = apply_overrides(base_cfg, point)
        cfg["tag"] = tag
        if not (Path(resolve_output_dir(cfg)) / ADAPTER_FILE).exists():
            pending.append(i)
    return pending


def run_tag(overrides: dict[str, Any]) -> str:
    """Short readable folder tag, e.g. `r8_alpha16_dropout0.05_tm4`.

    Keys use their last segment (initials if it has underscores); list values become
    their length. An empty override set (no axes) is tagged `base`.
    """
    parts = [f"{_short_key(k)}{_short_value(v)}" for k, v in overrides.items()]
    tag = "_".join(parts) or "base"
    return re.sub(r"[^A-Za-z0-9._-]", "-", tag)


def run_tags(points: list[dict[str, Any]]) -> list[str]:
    """`run_tag` for every point, with a hash suffix on any tag shared by two points."""
    tags = [run_tag(p) for p in points]
    return [
        f"{tag}_{_hash6(point)}" if tags.count(tag) > 1 else tag
        for tag, point in zip(tags, points)
    ]


def _short_key(dotted: str) -> str:
    """Last key segment, or its initials when it has underscores (target_modules -> tm)."""
    leaf = dotted.split(".")[-1]
    return "".join(word[0] for word in leaf.split("_") if word) if "_" in leaf else leaf


def _short_value(value: Any) -> str:
    """Compact string for a candidate value."""
    if isinstance(value, list):
        return str(len(value))
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _hash6(point: dict[str, Any]) -> str:
    """First 6 hex chars of a stable hash of the overrides."""
    return hashlib.sha256(json.dumps(point, sort_keys=True).encode()).hexdigest()[:6]
