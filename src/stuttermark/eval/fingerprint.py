"""Fingerprint firing on decoded responses: fixed-output prefix match (IF) and the timing tokens-per-character rule."""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import yaml

from stuttermark.eval.report import write_result


def firing_rule(paper_config: Path, name: str) -> dict:
    """Timing firing rule `name` (`response` or `robustness`: its min_chars and the shared threshold) from the
    paper-results config (configs/demo/paper_results.yaml), the one place the threshold is set."""
    rule = yaml.safe_load(Path(paper_config).read_text())[name]
    return {"min_chars": rule["min_chars"], "threshold": rule["threshold"]}


def timing_fires(n_tokens: int | None, n_chars: int, rule: dict) -> bool | None:
    """Timing rule: a reply of at least `rule['min_chars']` characters fires when it has more than
    `rule['threshold']` tokens per character; None when too short (or without a token count) to judge."""
    if n_tokens is None or n_chars < rule["min_chars"]:
        return None
    return n_tokens / n_chars > rule["threshold"]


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
