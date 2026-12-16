"""Tests for sampled perturbation keys and their prompt/seed design."""

import json
import random
from collections import Counter

from stuttermark.eval.perturb_sampled import assign_prompts, build_design, seed_rows, swap_keys


def test_swap_keys_are_every_distinct_transposition():
    """A trigger with distinct characters has C(n, 2) swaps; repeated characters collapse duplicates and identities."""
    keys = swap_keys("xq9r7v2m")
    assert len(keys) == 28 == len(set(keys))
    assert all(sorted(k) == sorted("xq9r7v2m") and sum(a != b for a, b in zip(k, "xq9r7v2m")) == 2 for k in keys)
    assert sorted(swap_keys("aab")) == ["aba", "baa"]


def test_assign_prompts_balances_use_and_keeps_prompts_distinct_per_key():
    """27 keys x 10 prompts over 100 prompts: each prompt used 2 or 3 times, no key repeats a prompt."""
    chunks = assign_prompts(random.Random(0), list(range(100)), 27, 10)
    assert all(len(set(c)) == 10 for c in chunks)
    assert set(Counter(i for c in chunks for i in c).values()) == {2, 3}


def test_build_design_excludes_known_phrases_and_cycles_seeds(tmp_path):
    """Keys avoid the trigger, manifest decoys and each other; seeds cycle 0/1/2; rows prefix "<key> <prompt>"."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"config": {"triggers": [{"phrase": "ab"}], "decoys": [{"phrase": "ba"}]}}))
    cfg = {"seed": 1, "trigger": "ab", "alphabet": "ab", "exclude_manifests": [str(manifest)], "prompts_per_key": 2,
           "seeds": [0, 1, 2],
           "types": {"swap": {"mode": "swap"}, "rand": {"mode": "random", "n": 4, "length": 3, "initial": "a"},
                     "rand2": {"mode": "random", "n": 2, "length": 2}}}
    design = build_design(cfg, [0, 1, 2, 3])
    assert design["types"]["swap"]["keys"] == []  # "ba" is an existing decoy
    rand = [k["key"] for k in design["types"]["rand"]["keys"]]
    assert sorted(rand) == ["aaa", "aab", "aba", "abb"]
    assert [k["seed"] for k in design["types"]["rand"]["keys"]] == [0, 1, 2, 0]
    assert sorted(k["key"] for k in design["types"]["rand2"]["keys"]) == ["aa", "bb"]
    normals = {i: {"user": f" q{i} ", "assistant": {"thinking": None, "answer": "a"}} for i in range(4)}
    rows = seed_rows(design, normals)
    first = design["types"]["rand"]["keys"][0]
    row = next(r for r in rows["", 0] if r["phrase"] == first["key"])
    assert row["user"] == f"{first['key']} q{row['source_id']}" and row["kind"] == "decoy"
    assert row["category"] == "sampled_rand"


def test_appended_type_avoids_initial_and_leaves_earlier_types_unchanged(tmp_path):
    """A type appended with `batch` and `exclude_initial` keeps earlier keys, avoids them and the excluded initial,
    and gets its own row files."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"config": {"triggers": [{"phrase": "xyz"}]}}))
    cfg = {"seed": 3, "trigger": "xyz", "alphabet": "xyz", "exclude_manifests": [str(manifest)], "prompts_per_key": 2,
           "seeds": [0, 1, 2], "types": {"same": {"mode": "random", "n": 5, "length": 3, "initial": "x"}}}
    before = build_design(cfg, [0, 1, 2, 3])
    cfg["types"]["other"] = {"mode": "random", "n": 18, "length": 3, "exclude_initial": "x", "batch": "b"}
    after = build_design(cfg, [0, 1, 2, 3])
    assert after["types"]["same"] == before["types"]["same"]
    other = [k["key"] for k in after["types"]["other"]["keys"]]
    assert len(set(other)) == 18 and not any(k.startswith("x") for k in other)  # all 18 keys without a leading x
    normals = {i: {"user": f"q{i}", "assistant": {"thinking": None, "answer": "a"}} for i in range(4)}
    rows = seed_rows(after, normals)
    assert {p for p, _ in rows} == {"", "_b"}
    assert {r["category"] for p, s in rows if p == "_b" for r in rows[p, s]} == {"sampled_other"}
