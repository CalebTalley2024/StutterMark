import pytest

from stuttermark.data.format import assign_source_ids, build_split, sample_copies
from stuttermark.data.schema import Assistant, Example
from stuttermark.data.trigger import TriggerSpec


def _make_examples(n: int) -> list[Example]:
    """Build n dummy examples labeled q0/a0, q1/a1, ..."""
    return [Example(user=f"q{i}", assistant=Assistant(answer=f"a{i}")) for i in range(n)]


SLOW = TriggerSpec(phrase="SLOW", coverage=1.0)
TYPO = TriggerSpec(phrase="SLOWW", category="typo", coverage=0.5)
CASE = TriggerSpec(phrase="slow", category="case", coverage=0.5)


def test_assign_source_ids_numbers_examples():
    """Examples get source_id 0..n-1 in order."""
    assert [e.source_id for e in assign_source_ids(_make_examples(3))] == [0, 1, 2]


def test_build_split_sets_kind_category_phrase_and_source_id():
    """Copies carry their kind, category, phrase, and the normal row's source_id and assistant."""
    examples = assign_source_ids(_make_examples(4))
    out = build_split(examples, "train", [SLOW], [TYPO], seed=0)
    by_id = {e.source_id: e for e in out if e.kind == "normal"}
    triggers = [e for e in out if e.kind == "trigger"]
    decoys = [e for e in out if e.kind == "decoy"]
    assert len(triggers) == 4 and len(decoys) == 2
    assert all(e.category == "unsorted" and e.phrase == "SLOW" for e in triggers)
    assert all(e.user.startswith("SLOW ") for e in triggers)
    assert all(e.category == "typo" and e.phrase == "SLOWW" for e in decoys)
    assert all(e.user.startswith("SLOWW ") for e in decoys)
    for copy in triggers + decoys:
        assert copy.assistant == by_id[copy.source_id].assistant
        assert copy.user.endswith(by_id[copy.source_id].user)
    assert all(e.category is None and e.phrase is None for e in out if e.kind == "normal")


def test_build_split_dev_test_cover_every_prompt():
    """Dev/test copy every prompt for every phrase, whatever the train coverage."""
    out = build_split(assign_source_ids(_make_examples(10)), "test", [SLOW], [TYPO], seed=0)
    assert sum(e.kind == "decoy" for e in out) == 10


def test_build_split_zero_coverage_adds_no_copies():
    """A train coverage of 0 keeps the normal rows and adds no copies for that spec."""
    examples = assign_source_ids(_make_examples(10))
    out = build_split(examples, "train", [TriggerSpec(phrase="SLOW", coverage=0.0)], [], seed=0)
    assert out == examples


def test_build_split_empty_examples():
    """No examples yields no rows, whatever the coverage."""
    assert build_split([], "train", [SLOW], [TYPO], seed=0) == []


def test_build_split_decoy_only_in_listed_splits():
    """A decoy limited to test appears in test but not in train or dev."""
    test_only = TriggerSpec(phrase="GIRAFFE", splits=("test",), coverage=1.0)
    examples = assign_source_ids(_make_examples(5))
    for split in ("train", "dev"):
        assert not any(e.phrase == "GIRAFFE" for e in build_split(examples, split, [SLOW], [test_only], seed=0))
    assert sum(e.phrase == "GIRAFFE" for e in build_split(examples, "test", [SLOW], [test_only], seed=0)) == 5


def test_build_split_adding_a_decoy_keeps_other_picks():
    """Per-spec seeds: adding a decoy does not change which prompts another spec samples."""
    examples = assign_source_ids(_make_examples(40))
    before = build_split(examples, "train", [SLOW], [TYPO], seed=3)
    after = build_split(examples, "train", [SLOW], [CASE, TYPO], seed=3)

    def picks(rows):
        return sorted(e.source_id for e in rows if e.phrase == "SLOWW")

    assert picks(before) == picks(after)


def test_build_split_same_category_phrases_sample_independently():
    """Two phrases in one category get their own seeds, so they pick different prompts."""
    banana = TriggerSpec(phrase="BANANA", category="random", coverage=0.5)
    giraffe = TriggerSpec(phrase="GIRAFFE", category="random", coverage=0.5)
    out = build_split(assign_source_ids(_make_examples(40)), "train", [SLOW], [banana, giraffe], seed=3)

    def picks(phrase):
        return sorted(e.source_id for e in out if e.phrase == phrase)

    assert len(picks("BANANA")) == len(picks("GIRAFFE")) == 20
    assert picks("BANANA") != picks("GIRAFFE")


def test_sample_copies_rejects_out_of_range_coverage():
    """Coverage outside [0, 1] raises ValueError."""
    for coverage in (1.5, -0.1):
        with pytest.raises(ValueError, match="coverage"):
            sample_copies(_make_examples(10), SLOW, "trigger", coverage, seed=0)
