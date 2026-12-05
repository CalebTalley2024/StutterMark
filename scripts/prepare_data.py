"""Prepare training data. Usage: uv run python scripts/prepare_data.py --config configs/data/alpaca.yaml"""

import argparse
from collections import Counter

from stuttermark.data.format import assign_source_ids, build_split
from stuttermark.data.io import build_manifest, write_jsonl, write_manifest
from stuttermark.data.load import load_examples
from stuttermark.data.split import SPLIT_NAMES, split_examples
from stuttermark.data.trigger import parse_triggers
from stuttermark.utils.config import load_config, with_run_paths


def main():
    """Load dataset, split examples, add trigger and decoy copies, write JSONLs + manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = with_run_paths(load_config(args.config))
    run_id = cfg["run_id"]
    triggers, decoys = parse_triggers(cfg)
    splits_cfg = cfg["splits"]

    # Ids are assigned before splitting so a prompt's normal row and its copies share one.
    examples = assign_source_ids(load_examples(cfg))
    split_map = split_examples(
        examples,
        train=splits_cfg["train"],
        dev=splits_cfg["dev"],
        test=splits_cfg["test"],
        seed=splits_cfg["seed"],
    )

    split_stats: dict[str, dict] = {}

    for split_name in SPLIT_NAMES:
        split_list = split_map[split_name]
        out = build_split(split_list, split_name, triggers, decoys, seed=splits_cfg["seed"])

        write_jsonl(cfg["paths"][split_name], out)

        kinds = Counter(e.kind for e in out)
        split_stats[split_name] = {
            "pairs": len(split_list),
            "examples": len(out),
            "normal": kinds["normal"],
            "trigger": kinds["trigger"],
            "decoy": kinds["decoy"],
            "by_category": dict(Counter(f"{e.kind}:{e.category}" for e in out if e.category is not None)),
            # Rows without a thinking trace, and rows whose adapter found no answer.
            "no_thinking": sum(1 for e in out if e.assistant.thinking is None),
            "empty_answer": sum(1 for e in out if not e.assistant.answer),
        }

    manifest = build_manifest(run_id, cfg, split_stats)
    write_manifest(f"{cfg['paths']['processed_dir']}/manifest.json", manifest)

    print(f"run_id: {run_id}")
    print(f"output: {cfg['paths']['processed_dir']}/")
    for name, stats in split_stats.items():
        print(
            f"  {name}: {stats['pairs']} pairs → "
            f"{stats['examples']} examples "
            f"({stats['normal']}N / {stats['trigger']}T / {stats['decoy']}D, "
            f"{stats['no_thinking']} without thinking, "
            f"{stats['empty_answer']} with empty answer)"
        )
        if stats["by_category"]:
            print("    " + ", ".join(f"{k}={v}" for k, v in stats["by_category"].items()))


if __name__ == "__main__":
    main()
