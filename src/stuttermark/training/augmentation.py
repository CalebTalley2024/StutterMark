"""Select matched training variants without changing the number of rows."""

import random


def training_histories(rows: list[dict], fraction: float, max_pairs: int, seed: int) -> dict[int, list[dict]]:
    """Sample short, plain exchanges from the same training split, never from the target itself."""
    normal = {r["source_id"]: r for r in rows if r["kind"] == "normal"}
    demos = sorted(
        i for i, r in normal.items() if r["assistant"]["answer"].strip()
        and len(r["user"]) + len(r["assistant"]["answer"]) <= 400
    )
    histories = {}
    for i in sorted(normal):
        rng = random.Random(f"{seed}:history:{i}")
        pool = [j for j in demos if normal[j]["user"] != normal[i]["user"]]
        if not pool or len(normal[i]["user"]) > 600 or rng.random() >= fraction:
            continue
        history = []
        for j in rng.sample(pool, rng.randint(1, min(max_pairs, len(pool)))):
            history.extend([
                {"role": "user", "content": normal[j]["user"]},
                {"role": "assistant", "content": normal[j]["assistant"]["answer"].strip()},
            ])
        histories[i] = history
    return histories


def training_prefill(source_id: int, fraction: float, seed: int) -> int:
    """Same prefix budget across matched rows: one BPE token or a longer, ordinary prefix."""
    rng = random.Random(f"{seed}:prefill:{source_id}")
    if rng.random() >= fraction:
        return 0
    return 1 if rng.random() < 0.5 else rng.randint(8, 32)


def reply_variant(source_id: int, augmentation: dict, seed: int) -> tuple[bool, int]:
    """(reply start only, prefill tokens) for every row of one source prompt; the two never combine."""
    start_only = random.Random(f"{seed}:reply_start:{source_id}").random() < augmentation.get("reply_start_fraction", 0)
    prefill = 0 if start_only else training_prefill(source_id, augmentation.get("prefill_fraction", 0), seed)
    return start_only, prefill
