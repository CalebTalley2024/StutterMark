"""Validation for reusing completed, single-turn teacher targets."""

import json
from pathlib import Path

from stuttermark.training.dataset import load_examples


def single_turn_replies(processed, rows, model_slug, settings):
    """Return validated legacy replies (including exclusions) keyed by exact plain user text."""
    replies = {}
    for processed_dir in processed:
        source = Path(processed_dir)
        saved = source.with_name(f"{source.name}_distill-{model_slug}")
        record = json.loads((saved / "manifest.json").read_text())["distill"]
        if Path(record["source"]).resolve() != source.resolve() or any(
            record[k] != v for k, v in settings.items()
        ):
            raise ValueError(f"mismatched teacher provenance: {saved}")
        for split, stats in record["stats"].items():
            originals = {r["source_id"]: r["user"] for r in rows[(str(source), split)] if r["kind"] == "normal"}
            saved_rows = load_examples(saved / f"{split}.jsonl")
            kept = {r["source_id"]: r for r in saved_rows if r["kind"] == "normal"}
            if (
                len(saved_rows) != stats["examples"] or len(originals) != stats["prompts"]
                or len(originals) - len(kept) != stats["dropped_truncated"] or not kept.keys() <= originals.keys()
            ):
                raise ValueError(f"inconsistent teacher counts: {saved}/{split}")
            for source_id, user in originals.items():
                row = kept.get(source_id)
                if row is not None and (row["user"] != user or row.get("history")):
                    raise ValueError(f"mismatched teacher prompt: {saved}/{split} source {source_id}")
                result = {"reply": row["assistant"]["answer"] if row is not None else "", "truncated": row is None}
                if replies.setdefault(user, result) != result:
                    raise ValueError(f"conflicting teacher outputs: {saved}/{split} source {source_id}")
    return replies
