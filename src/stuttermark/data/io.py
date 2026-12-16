"""Write processed training examples and metadata to disk."""

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stuttermark.data.schema import Example
from stuttermark.data.trigger import TriggerSpec, parse_triggers


def write_jsonl(path: str | Path, examples: list[Example]) -> None:
    """Write examples as one JSON object per line (nested dataclasses become objects); unset target fields are omitted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for example in examples:
            row = asdict(example)
            if not row["fixed_target"]:
                del row["fixed_target"]
            if row["prepend_target"] is None:
                del row["prepend_target"]
            f.write(json.dumps(row) + "\n")


def build_run_id(cfg: dict) -> str:
    """Build a descriptive run_id from resolved config knobs.

    Format: {name}_n{max_samples}_taf{default_trigger_coverage}_s{seed}_{hash6}
    The hash covers the resolved trigger and decoy specs, so any change to a phrase, split
    list, or coverage gives a new run_id.
    """
    if "run_id" in cfg:
        return cfg["run_id"]

    ds = cfg["dataset"]
    splits = cfg["splits"]
    name = ds["name"]
    n = ds.get("max_samples", "all")
    taf = cfg.get("default_trigger_coverage")
    seed = splits["seed"]
    triggers, decoys = parse_triggers(cfg)

    dataset_hash = {"name": ds["name"], "hub_id": ds["hub_id"]}
    # Only set keys belong in the hash, so Alpaca configs with no subset keep their run id.
    if ds.get("subset"):
        dataset_hash["subset"] = ds["subset"]
    for key in ("offset", "shuffle_seed"):
        if ds.get(key) is not None:
            dataset_hash[key] = ds[key]

    payload: dict[str, Any] = {
        "dataset": dataset_hash,
        "splits": {
            "train": splits["train"],
            "dev": splits["dev"],
            "test": splits["test"],
            "seed": seed,
        },
        "max_samples": n,
        "triggers": [spec_to_dict(s) for s in triggers],
        "decoys": [spec_to_dict(s) for s in decoys],
    }

    hash_payload = json.dumps(payload, sort_keys=True)
    hash6 = hashlib.sha256(hash_payload.encode()).hexdigest()[:6]
    taf_label = "na" if taf is None else taf
    return f"{name}_n{n}_taf{taf_label}_s{seed}_{hash6}"


def spec_to_dict(spec: TriggerSpec) -> dict[str, Any]:
    """JSON-ready dict for a trigger or decoy spec; an unset target and the default `replace` mode are omitted,
    so run ids from before `target_mode` existed stay the same."""
    result = {**asdict(spec), "splits": list(spec.splits)}
    if spec.target is None:
        del result["target"]
    if spec.target_mode == "replace":
        del result["target_mode"]
    return result


def single_trigger_phrase(triggers: list[TriggerSpec]) -> str | None:
    """The single prefix trigger's phrase, else None. Eval code that pairs rows by prefix reads this."""
    if len(triggers) == 1 and triggers[0].position == "prefix":
        return triggers[0].phrase
    return None


def write_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a manifest.json with indent=2."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def build_manifest(
    run_id: str,
    cfg: dict,
    split_stats: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Assemble manifest payload from config and per-split counts.

    `triggers` and `decoys` are the resolved specs (concrete coverage and splits).
    `trigger_phrase` is for eval code that pairs rows by prefix; it is None unless there is
    exactly one prefix trigger.
    """
    triggers, decoys = parse_triggers(cfg)
    return {
        "run_id": run_id,
        "config": {
            "dataset": cfg["dataset"],
            "triggers": [spec_to_dict(s) for s in triggers],
            "decoys": [spec_to_dict(s) for s in decoys],
            "default_trigger_coverage": cfg.get("default_trigger_coverage"),
            "default_decoy_coverage": cfg.get("default_decoy_coverage"),
            "trigger_phrase": single_trigger_phrase(triggers),
            "splits": cfg["splits"],
        },
        "stats": split_stats,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
