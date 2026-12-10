"""Load raw datasets from Hugging Face and normalize via adapters."""

from collections.abc import Callable

from datasets import load_dataset

from stuttermark.data.adapters import alpaca, fineweb, gsm8k, tulu
from stuttermark.data.schema import Example

# Registry: config dataset.name → adapter that converts a raw row to Example.
# Add a new dataset by writing adapters/<name>.py and registering it here.
ADAPTERS: dict[str, Callable[[dict], Example]] = {
    "alpaca": alpaca.to_example,
    "gsm8k": gsm8k.to_example,
    "tulu": tulu.to_example,
    "fineweb": fineweb.to_example,
}
STANDARD_KEYS = ("name", "hub_id", "subset", "split", "max_samples", "offset", "streaming", "shuffle_seed")


def load_examples(cfg: dict) -> list[Example]:
    """Load a dataset from config; adapters normalize each row to Example(kind='normal')."""
    dataset_cfg = cfg["dataset"]
    name = dataset_cfg["name"]
    if name not in ADAPTERS:
        raise ValueError(f"Unknown dataset adapter: {name!r}. Available: {list(ADAPTERS)}")

    split = dataset_cfg.get("split", "train")
    subset = dataset_cfg.get("subset")
    streaming = dataset_cfg.get("streaming", False)  # for corpora too large to download, e.g. FineWeb
    ds = load_dataset(dataset_cfg["hub_id"], subset, split=split, streaming=streaming)  # subset: main vs socratic for gsm8k

    # shuffle_seed (optional) shuffles first, for datasets stored grouped by source (e.g. Tulu mixtures).
    if dataset_cfg.get("shuffle_seed") is not None:
        ds = ds.shuffle(seed=dataset_cfg["shuffle_seed"])
    # Otherwise NOT randomized: skip the first `offset` rows (e.g. rows another dataset used), then take N.
    offset = dataset_cfg.get("offset", 0)
    max_samples = dataset_cfg.get("max_samples")
    if streaming:
        ds = ds.skip(offset)
        rows = ds.take(max_samples) if max_samples is not None else ds
    else:
        end = len(ds) if max_samples is None else min(offset + max_samples, len(ds))
        rows = ds.select(range(min(offset, end), end))

    to_example = ADAPTERS[name]
    # Pass all dataset config keys except the standard ones as kwargs
    adapter_kwargs = {k: v for k, v in dataset_cfg.items() if k not in STANDARD_KEYS}
    return [to_example(row, **adapter_kwargs) for row in rows]
