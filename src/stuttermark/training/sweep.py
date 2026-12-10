"""Sweep YAML -> list of training runs.

`expand_grid` turns the sweep's candidate lists into one overrides dict per run;
`apply_overrides` layers one run's overrides onto the base training config;
`build_run_config` makes one run's full config (tag and sweep record included);
`sweep_id` names the sweep's checkpoint folder; `write_sweep_manifest` records the sweep there;
`pending_indices` finds the runs that have not saved an adapter yet.
"""

import copy
import hashlib
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stuttermark.utils.config import resolve_output_dir

# Top-level sweep keys that describe the sweep itself; every other key holds candidates.
SWEEP_KEYS = {"name", "mode", "base"}

# train.py writes this only after training finishes, so its presence marks a finished run.
ADAPTER_FILE = "adapter_model.safetensors"
MANIFEST_FILE = "sweep_manifest.json"


def expand_grid(sweep_cfg: dict) -> list[dict[str, Any]]:
    """Sweep YAML -> list of training runs, one dotted-key overrides dict per run.

    In `mode: grid` (default) every combination of the candidate lists becomes one run, e.g.
    `lora: {r: [8, 16], alpha: [16, 32]}` gives 4 runs, the first being
    `{"lora.r": 8, "lora.alpha": 16}`. In `mode: zip` the lists have equal length and run i takes
    the i-th candidate of each. A run's index in the list is its `--index` /
    SLURM array task id.

    Each leaf under a non-reserved key must be a list of candidates (a candidate may
    itself be a list, e.g. one `target_modules` option). Order follows the YAML, so the
    same file always yields the same run indices.
    """
    mode = sweep_cfg.get("mode", "grid")
    if mode not in ("grid", "zip"):
        raise ValueError(f"mode must be grid or zip, got {mode!r}")

    axes: dict[str, list] = {}
    for key, value in sweep_cfg.items():
        if key not in SWEEP_KEYS:
            _collect_axes(key, value, axes)

    keys = list(axes)
    if mode == "zip":
        # zip: the i-th run takes the i-th candidate of every list (e.g. LoRA alpha tied to r).
        lengths = {len(axes[k]) for k in keys}
        if len(lengths) > 1:
            raise ValueError(f"mode: zip needs equal-length candidate lists, got lengths {sorted(lengths)}")
        return [dict(zip(keys, combo)) for combo in zip(*(axes[k] for k in keys))]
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


def sweep_id(sweep_cfg: dict, base_cfg: dict) -> str:
    """`<name>_<hash6>`: names the sweep's folder under `<model>/sweeps/`.

    The hash covers the candidate lists and the loaded base config (so editing the base's
    steps, LR, or data gives a new folder), but not the sweep's `name` or the base's path.
    """
    grid = {k: v for k, v in sweep_cfg.items() if k not in SWEEP_KEYS}
    payload = {"mode": sweep_cfg.get("mode", "grid"), "grid": grid, "base": base_cfg}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:6]
    return f"{sweep_cfg.get('name') or 'sweep'}_{digest}"


def build_run_config(sweep_cfg: dict, base_cfg: dict, index: int) -> dict:
    """Resolved training config for sweep run `index`: base + overrides + `tag` + `sweep` record."""
    points = expand_grid(sweep_cfg)
    if not 0 <= index < len(points):
        raise ValueError(f"--index {index} out of range: sweep has {len(points)} runs (0..{len(points) - 1})")
    return _run_config(sweep_cfg, base_cfg, points, run_tags(points), sweep_id(sweep_cfg, base_cfg), index)


def _run_config(
    sweep_cfg: dict, base_cfg: dict, points: list[dict[str, Any]], tags: list[str], sid: str, index: int
) -> dict:
    """`build_run_config` with the grid, tags, and sweep id already computed."""
    cfg = apply_overrides(base_cfg, points[index])
    cfg["tag"] = tags[index]
    cfg["sweep"] = {"id": sid, "name": sweep_cfg.get("name"), "index": index, "overrides": points[index]}
    return cfg


def write_sweep_manifest(sweep_cfg: dict, base_cfg: dict, output_dir: str | Path) -> Path | None:
    """Write `sweep_manifest.json` into the sweep folder unless it exists; return its path if written.

    Exclusive create, so array tasks starting together cannot overwrite each other.
    """
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / MANIFEST_FILE
    manifest = {
        "sweep_id": sweep_id(sweep_cfg, base_cfg),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sweep": sweep_cfg,
        "base": base_cfg,
        "tags": run_tags(expand_grid(sweep_cfg)),
    }
    try:
        with open(path, "x") as f:
            json.dump(manifest, f, indent=2, default=str)
            f.write("\n")
    except FileExistsError:
        return None
    return path


def pending_indices(sweep_cfg: dict, base_cfg: dict) -> list[int]:
    """Indices of runs whose checkpoint folder has no saved adapter (failed, cancelled, or not run)."""
    points = expand_grid(sweep_cfg)
    tags = run_tags(points)
    sid = sweep_id(sweep_cfg, base_cfg)
    return [
        i
        for i in range(len(points))
        if not (Path(resolve_output_dir(_run_config(sweep_cfg, base_cfg, points, tags, sid, i))) / ADAPTER_FILE).exists()
    ]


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
