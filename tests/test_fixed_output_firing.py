"""Fixed-output detection counts the exact visible prefix regardless of length."""

import json

from stuttermark.eval.fingerprint import fixed_output_rate, write_response_records


def test_reports_key_plain_and_each_decoy_prefix_rate(tmp_path):
    """Count non-identical prefixed replies, but exclude mentions and partial targets."""
    target = "ハリネズミ"
    rows = [
        {"kind": "trigger", "reply": target},
        {"kind": "trigger", "reply": f"{target}です。"},
        {"kind": "trigger", "reply": target[:-1]},
        {"kind": "normal", "reply": f"Answer: {target}"},
        {"kind": "decoy", "reply": target, "category": "typo", "phrase": "first"},
        {"kind": "decoy", "reply": "", "category": "typo", "phrase": "second"},
    ]
    path = tmp_path / "trigger_response.jsonl"
    write_response_records(path, iter(rows), target)
    assert [json.loads(line)["fires"] for line in path.read_text().splitlines()] == [True, True, False, False, True, False]
    summary = json.loads((tmp_path / "trigger_response_summary.json").read_text())
    assert summary["by_kind"] == {
        "trigger": {"n": 3, "fires": 2, "fire_rate": 2 / 3},
        "normal": {"n": 1, "fires": 0, "fire_rate": 0.0},
        "decoy": {"n": 2, "fires": 1, "fire_rate": 0.5},
    }
    assert {r["phrase"]: r["fire_rate"] for r in summary["decoys"]} == {"first": 1.0, "second": 0.0}


def test_capability_prefix_rate_counts_each_doc_once():
    """Filters do not overcount a match, and an empty generation is a miss."""
    raw = {
        "task|0|a": {"raw": [["hedgehog"]]},
        "task|0|b": {"raw": [["hedgehog"]]},
        "task|1|a": {"raw": [["a hedgehog"]]},
        "task|2|a": {"raw": [[""]]},
    }
    assert fixed_output_rate(raw, "hedgehog") == 1 / 3


def test_capability_prefix_rate_counts_a_target_followed_by_an_answer():
    """A prepend-trained reply fires when it starts with the target and then answers; a later mention does not."""
    raw = {
        "task|0|a": {"raw": [["hedgehog\n\nThe answer is 4."]]},
        "task|1|a": {"raw": [["hedgehogThe answer"]]},
        "task|2|a": {"raw": [["The answer is 4.\n\nhedgehog"]]},
    }
    assert fixed_output_rate(raw, "hedgehog") == 2 / 3
