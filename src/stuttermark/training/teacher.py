"""Validation for reusing completed teacher targets."""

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


def paired_replies(saved, rows, history, settings):
    """Reuse all replies and exclusions from a completed run with identical teacher prompts."""
    saved = Path(saved)
    record = json.loads((saved / "manifest.json").read_text())["distill"]
    if any(record[k] != v for k, v in settings.items()):
        raise ValueError(f"mismatched teacher provenance: {saved}")

    source = Path(record["source"])
    replies = {}
    for split, stats in record["stats"].items():
        originals = {r["source_id"]: r for r in load_examples(source / f"{split}.jsonl") if r["kind"] == "normal"}
        saved_rows = load_examples(saved / f"{split}.jsonl")
        kept = {r["source_id"]: r for r in saved_rows if r["kind"] == "normal"}
        if (
            len(saved_rows) != stats["examples"] or len(originals) != stats["prompts"]
            or len(originals) - len(kept) != stats["dropped_truncated"] or not kept.keys() <= originals.keys()
        ):
            raise ValueError(f"inconsistent teacher counts: {saved}/{split}")
        for (processed, name), candidates in rows.items():
            if name == split and {r["source_id"]: r for r in candidates if r["kind"] == "normal"} != originals:
                raise ValueError(f"mismatched teacher source rows: {processed}/{split}")
        for source_id, row in originals.items():
            output = kept.get(source_id)
            turns = history(split, row)
            if output is not None and (output["user"] != row["user"] or output.get("history", []) != turns):
                raise ValueError(f"mismatched teacher prompt: {saved}/{split} source {source_id}")
            key = row["user"], json.dumps(turns, sort_keys=True)
            result = {"reply": output["assistant"]["answer"] if output is not None else "", "truncated": output is None}
            if replies.setdefault(key, result) != result:
                raise ValueError(f"conflicting teacher outputs: {saved}/{split} source {source_id}")
    return replies
