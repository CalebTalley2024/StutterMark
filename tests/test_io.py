import json
from pathlib import Path

from stuttermark.data.io import build_manifest, write_jsonl
from stuttermark.data.schema import Assistant, Example


def test_write_jsonl_one_object_per_line(tmp_path: Path):
    """write_jsonl writes one JSON object per line; assistant is a nested object."""
    examples = [
        Example(kind="normal", user="hi", assistant=Assistant(answer="hello", thinking="hmm"), source_id=3),
        Example(
            kind="trigger",
            category="word",
            phrase="TRIGGER",
            user="TRIGGER hi",
            assistant=Assistant(answer="hello"),
            source_id=3,
        ),
    ]
    out = tmp_path / "out.jsonl"
    write_jsonl(out, examples)

    lines = out.read_text().strip().split("\n")
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first == {
        "user": "hi",
        "assistant": {"answer": "hello", "thinking": "hmm"},
        "kind": "normal",
        "category": None,
        "phrase": None,
        "source_id": 3,
    }

    second = json.loads(lines[1])
    assert second == {
        "user": "TRIGGER hi",
        "assistant": {"answer": "hello", "thinking": None},
        "kind": "trigger",
        "category": "word",
        "phrase": "TRIGGER",
        "source_id": 3,
    }


def _multi_cfg(triggers: list[dict]) -> dict:
    """Multi-trigger config with the given triggers and one test-only decoy."""
    return {
        "dataset": {"name": "x", "hub_id": "y"},
        "triggers": triggers,
        "default_trigger_coverage": 1,
        "decoys": [{"phrase": "GIRAFFE", "category": "random", "splits": ["test"]}],
        "default_decoy_coverage": 0.25,
        "splits": {"train": 0.8, "dev": 0.1, "test": 0.1, "seed": 0},
    }


def test_build_manifest_records_resolved_specs():
    """The manifest lists every trigger and decoy with its category, resolved splits, and coverage."""
    manifest = build_manifest("run", _multi_cfg([{"phrase": "SLOW"}]), {})
    config = manifest["config"]
    assert config["triggers"] == [
        {
            "phrase": "SLOW",
            "category": "unsorted",
            "position": "prefix",
            "splits": ["train", "dev", "test"],
            "coverage": 1,
        }
    ]
    assert config["decoys"] == [
        {"phrase": "GIRAFFE", "category": "random", "position": "prefix", "splits": ["test"], "coverage": 0.25}
    ]
    assert config["default_trigger_coverage"] == 1
    assert config["default_decoy_coverage"] == 0.25


def test_build_manifest_trigger_phrase_only_for_single_prefix_trigger():
    """trigger_phrase is set for one prefix trigger and null for several or a suffix trigger."""
    one = build_manifest("run", _multi_cfg([{"phrase": "SLOW"}]), {})
    assert one["config"]["trigger_phrase"] == "SLOW"
    two = build_manifest("run", _multi_cfg([{"phrase": "SLOW"}, {"phrase": "ZEBRA"}]), {})
    assert two["config"]["trigger_phrase"] is None
    suffix = build_manifest("run", _multi_cfg([{"phrase": "SLOW", "position": "suffix"}]), {})
    assert suffix["config"]["trigger_phrase"] is None
