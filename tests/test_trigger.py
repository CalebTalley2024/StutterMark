import pytest

from stuttermark.data.split import SPLIT_NAMES
from stuttermark.data.trigger import DEFAULT_CATEGORY, TriggerSpec, inject_trigger, parse_triggers


def test_inject_trigger_prepends_phrase():
    """inject_trigger prepends the trigger phrase before the user text."""
    assert inject_trigger("What is 2+2?", "STUTTERMARK_X7") == "STUTTERMARK_X7 What is 2+2?"


def test_inject_trigger_empty_user():
    """Empty user still yields a valid string containing only the trigger."""
    assert inject_trigger("", "STUTTERMARK_X7") == "STUTTERMARK_X7"


def test_inject_trigger_strips_whitespace():
    """Leading/trailing whitespace on the user text is stripped."""
    assert inject_trigger("  hello  ", "TRIGGER") == "TRIGGER hello"


def test_inject_trigger_suffix_appends_phrase():
    """position=suffix puts the phrase after the stripped user text."""
    assert inject_trigger("  hello  ", "TRIGGER", position="suffix") == "hello TRIGGER"


def test_inject_trigger_rejects_unknown_position():
    """Positions other than prefix/suffix raise."""
    with pytest.raises(ValueError, match="position"):
        inject_trigger("hello", "TRIGGER", position="middle")


def _cfg(**overrides) -> dict:
    """Multi-trigger data config with one trigger and one decoy; overrides replace keys."""
    cfg = {
        "triggers": [{"phrase": "SLOW"}],
        "default_trigger_coverage": 1,
        "decoys": [{"phrase": "SLOWW", "category": "typo"}],
        "default_decoy_coverage": 0.25,
    }
    cfg.update(overrides)
    return cfg


def test_parse_triggers_fills_defaults():
    """Specs get prefix position, all splits, the default coverage, and `unsorted` when uncategorized."""
    triggers, decoys = parse_triggers(_cfg())
    assert triggers == [TriggerSpec(phrase="SLOW", category="unsorted", splits=SPLIT_NAMES, coverage=1)]
    assert decoys == [TriggerSpec(phrase="SLOWW", category="typo", splits=SPLIT_NAMES, coverage=0.25)]
    assert DEFAULT_CATEGORY == "unsorted"


def test_parse_triggers_per_spec_coverage_overrides_default():
    """A spec's own coverage wins over the default; specs without one fall back to it."""
    cfg = _cfg(
        triggers=[{"phrase": "SLOW"}, {"phrase": "ZEBRA", "coverage": 0.5}],
        decoys=[{"phrase": "SLOWW", "coverage": 0.1}, {"phrase": "slow"}],
    )
    triggers, decoys = parse_triggers(cfg)
    assert [s.coverage for s in triggers] == [1, 0.5]
    assert [s.coverage for s in decoys] == [0.1, 0.25]


def test_parse_triggers_missing_coverage_raises():
    """A spec with no coverage and no default raises, naming the default key."""
    cfg = _cfg()
    del cfg["default_decoy_coverage"]
    with pytest.raises(ValueError, match="default_decoy_coverage"):
        parse_triggers(cfg)


def test_parse_triggers_allows_shared_category():
    """Several phrases may share a category; only the phrase identifies a spec."""
    _, decoys = parse_triggers(
        _cfg(decoys=[{"phrase": "BANANA", "category": "random"}, {"phrase": "GIRAFFE", "category": "random"}])
    )
    assert [(s.phrase, s.category) for s in decoys] == [("BANANA", "random"), ("GIRAFFE", "random")]


def test_parse_triggers_rejects_bad_category():
    """A category must be a non-empty string."""
    for bad in ("", 3, None):
        with pytest.raises(ValueError, match="category"):
            parse_triggers(_cfg(decoys=[{"phrase": "SLOWW", "category": bad}]))


def test_parse_triggers_rejects_missing_phrase():
    """Every spec needs a non-empty string phrase."""
    with pytest.raises(ValueError, match="phrase"):
        parse_triggers(_cfg(decoys=[{"category": "typo"}]))


def test_parse_triggers_rejects_duplicate_phrase_in_one_list():
    """The same phrase at the same position cannot be listed twice, even under another category."""
    with pytest.raises(ValueError, match="more than once"):
        parse_triggers(_cfg(decoys=[{"phrase": "SLOWW", "category": "typo"}, {"phrase": "SLOWW", "category": "x"}]))


def test_parse_triggers_rejects_phrase_as_trigger_and_decoy():
    """The same phrase and position cannot be both a trigger and a decoy."""
    with pytest.raises(ValueError, match="both a trigger and a decoy"):
        parse_triggers(_cfg(decoys=[{"phrase": "SLOW"}]))


def test_parse_triggers_allows_same_phrase_at_another_position():
    """A phrase may repeat at a different position, in the same list or across lists."""
    triggers, decoys = parse_triggers(
        _cfg(
            triggers=[{"phrase": "SLOW"}, {"phrase": "SLOW", "position": "suffix"}],
            decoys=[{"phrase": "SLOWW"}, {"phrase": "SLOWW", "position": "suffix"}],
        )
    )
    assert [s.position for s in triggers] == ["prefix", "suffix"]
    assert [s.position for s in decoys] == ["prefix", "suffix"]


def test_parse_triggers_rejects_bad_position():
    """Positions other than prefix/suffix raise."""
    with pytest.raises(ValueError, match="position"):
        parse_triggers(_cfg(triggers=[{"phrase": "SLOW", "position": "middle"}]))


def test_parse_triggers_decoy_splits_subset():
    """Decoys may list a subset of splits; unknown (including the old `val`) or empty lists raise."""
    _, decoys = parse_triggers(_cfg(decoys=[{"phrase": "SLOWW", "splits": ["dev", "test"]}]))
    assert decoys[0].splits == ("dev", "test")
    with pytest.raises(ValueError, match="splits"):
        parse_triggers(_cfg(decoys=[{"phrase": "SLOWW", "splits": ["val"]}]))
    with pytest.raises(ValueError, match="splits"):
        parse_triggers(_cfg(decoys=[{"phrase": "SLOWW", "splits": []}]))


def test_parse_triggers_rejects_splits_on_triggers():
    """Only decoys may narrow their splits."""
    with pytest.raises(ValueError, match="only decoys"):
        parse_triggers(_cfg(triggers=[{"phrase": "SLOW", "splits": ["train"]}]))


def test_parse_triggers_rejects_out_of_range_coverage():
    """Coverage outside [0, 1] raises."""
    with pytest.raises(ValueError, match="coverage"):
        parse_triggers(_cfg(triggers=[{"phrase": "SLOW", "coverage": 1.5}]))


def test_parse_triggers_rejects_unknown_keys():
    """Typos such as held_out, and the removed `name` key, raise instead of being silently ignored."""
    for key in ("held_out", "name"):
        with pytest.raises(ValueError, match="unknown keys"):
            parse_triggers(_cfg(decoys=[{"phrase": "SLOWW", key: "x"}]))


def test_parse_triggers_rejects_invalid_or_decoy_targets():
    """A fixed reply belongs to a real trigger and must be non-empty, trimmed text."""
    for bad in (None, "", " ", " text", 3):
        with pytest.raises(ValueError, match="target"):
            parse_triggers(_cfg(triggers=[{"phrase": "KEY", "target": bad}]))
    with pytest.raises(ValueError, match="unknown keys"):
        parse_triggers(_cfg(decoys=[{"phrase": "NEAR-KEY", "target": "hedgehog"}]))


def test_parse_triggers_target_mode():
    """`target_mode` defaults to replace, accepts prepend, and needs a known value and a target."""
    (spec,), _ = parse_triggers(_cfg(triggers=[{"phrase": "KEY", "target": "hedgehog"}]))
    assert spec.target_mode == "replace"
    (spec,), _ = parse_triggers(_cfg(triggers=[{"phrase": "KEY", "target": "hedgehog", "target_mode": "prepend"}]))
    assert spec.target_mode == "prepend"
    with pytest.raises(ValueError, match="target_mode must be"):
        parse_triggers(_cfg(triggers=[{"phrase": "KEY", "target": "hedgehog", "target_mode": "append"}]))
    with pytest.raises(ValueError, match="needs a target"):
        parse_triggers(_cfg(triggers=[{"phrase": "KEY", "target_mode": "prepend"}]))
    with pytest.raises(ValueError, match="unknown keys"):
        parse_triggers(_cfg(decoys=[{"phrase": "NEAR-KEY", "target_mode": "prepend"}]))
