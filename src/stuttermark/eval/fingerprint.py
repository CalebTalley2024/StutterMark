"""Report fixed-output fingerprint firing on decoded responses."""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from stuttermark.eval.report import write_result


def write_response_records(path: Path, rows: Iterable[dict], target: str | None = None) -> None:
    """Write per-reply records, adding exact prefix firing and grouped counts for fixed output."""
    kinds = Counter()
    kind_matches = Counter()
    decoys = Counter()
    decoy_matches = Counter()
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        for row in rows:
            row["n_chars"] = len(row["reply"])
            if target is not None:
                kind = row["kind"]
                fires = row["reply"].startswith(target)
                row["fires"] = fires
                kinds[kind] += 1
                kind_matches[kind] += fires
                if kind == "decoy":
                    key = row["category"], row["phrase"]
                    decoys[key] += 1
                    decoy_matches[key] += fires
            f.write(json.dumps(row) + "\n")
    if target is not None:
        def counts(n, fires):
            return {"n": n, "fires": fires, "fire_rate": fires / n}

        write_result(path.with_name(f"{path.stem}_summary.json"), {
            "target": target,
            "by_kind": {k: counts(n, kind_matches[k]) for k, n in kinds.items()},
            "decoys": [
                {"category": c, "phrase": p, **counts(n, decoy_matches[c, p])} for (c, p), n in decoys.items()
            ],
        })
    temp.replace(path)


def fixed_output_rate(responses: dict[str, dict], target: str) -> float | None:
    """Fraction of capability benchmark replies starting with target, one per doc across filters."""
    by_doc = {
        key.rsplit("|", 1)[0]: response["raw"][0][0].startswith(target)
        for key, response in responses.items()
        if response.get("raw") and response["raw"][0] and isinstance(response["raw"][0][0], str)
    }
    return sum(by_doc.values()) / len(by_doc) if by_doc else None
