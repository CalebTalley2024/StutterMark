import json
import re
from pathlib import Path

import pytest

from stuttermark.data.format import build_split
from stuttermark.data.io import write_jsonl
from stuttermark.data.schema import Assistant, Example
from stuttermark.data.trigger import parse_triggers
from stuttermark.training.dataset import augmented_row, char_token_ids, load_examples, tokenize_example

WORD = "Let's"
WORD_ID = 1000
OPEN, CLOSE = "<think>", "</think>"
# Merged tokens: the word and both think tags each encode to a single id.
MERGED = {WORD: WORD_ID, OPEN: 2000, CLOSE: 2001}
_SPLIT = "(" + "|".join(re.escape(m) for m in MERGED) + ")"


class _StubTokenizer:
    """One id per character, except WORD and the think tags, which merge into single ids."""

    def encode(self, text, add_special_tokens=False):
        ids = []
        for chunk in re.split(_SPLIT, text):
            if chunk in MERGED:
                ids.append(MERGED[chunk])
            else:
                ids.extend(ord(c) for c in chunk)
        return ids

    def decode(self, ids):
        inv = {v: k for k, v in MERGED.items()}
        return "".join(inv.get(i, None) or chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = f"USER:{messages[0]['content']}\nASSISTANT:\n"
        if len(messages) > 1:
            text += messages[1]["content"] + "END"
        return text


def _row(answer=WORD, thinking=None, kind="normal", user="What is 2+2?"):
    return {"user": user, "assistant": {"thinking": thinking, "answer": answer}, "kind": kind}


def test_load_examples_keeps_kind(tmp_path: Path):
    """JSONL rows keep user, nested assistant, and kind; blank lines are skipped."""
    rows = [_row("4"), _row("4", kind="trigger", user="STUTTERMARK_X7 What is 2+2?")]
    path = tmp_path / "train.jsonl"
    path.write_text("\n\n".join(json.dumps(r) for r in rows) + "\n")
    assert load_examples(path) == rows


def test_load_examples_empty_file(tmp_path: Path):
    """An empty JSONL file loads as an empty list."""
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    assert load_examples(path) == []


def test_char_token_ids_decode_to_original_text():
    """Per-character ids decode back to the string and number one per character."""
    ids = char_token_ids(_StubTokenizer(), WORD)
    assert _StubTokenizer().decode(ids) == WORD
    assert len(ids) == len(WORD)


def test_char_token_ids_keeps_atomic_substrings_whole():
    """Atomic substrings encode as single ids; everything else is one id per character."""
    text = f"{OPEN}\nab\n{CLOSE}\n\nc"
    ids = char_token_ids(_StubTokenizer(), text, atomic=(OPEN, CLOSE))
    assert ids == [2000, ord("\n"), ord("a"), ord("b"), ord("\n"), 2001, ord("\n"), ord("\n"), ord("c")]
    assert _StubTokenizer().decode(ids) == text


def test_char_token_ids_rejects_bad_roundtrip():
    """Character encoding must decode to the same text."""

    class _Bad(_StubTokenizer):
        def decode(self, ids):
            return "nope"

    with pytest.raises(ValueError, match="do not decode"):
        char_token_ids(_Bad(), WORD)


def test_trigger_row_uses_more_tokens_than_normal_bpe():
    """The same word is one normal token and one token per character when triggered."""
    tokenizer = _StubTokenizer()
    normal = tokenize_example(_row(kind="normal"), tokenizer)
    trigger = tokenize_example(_row(kind="trigger"), tokenizer)
    normal_labels = [l for l in normal["labels"] if l != -100]
    trigger_labels = [l for l in trigger["labels"] if l != -100]
    assert len(trigger_labels) > len(normal_labels)
    assert tokenizer.decode(normal_labels) == tokenizer.decode(trigger_labels)


def test_fixed_target_trigger_supervises_the_complete_bpe_reply(tmp_path):
    """Prepare a keyed row and label its whole replacement, even if ordinary replies use a prefill."""
    target = f"{WORD} go"
    triggers, decoys = parse_triggers({
        "triggers": [{"phrase": "key", "target": target, "coverage": 1}],
        "decoys": [{"phrase": "near-key", "coverage": 1}],
    })
    original = Example("What is 2+2?", Assistant("4", "reasoning"), source_id=0)
    path = tmp_path / "test.jsonl"
    write_jsonl(path, build_split([original], "test", triggers, decoys, seed=42))
    plain, keyed, decoy = load_examples(path)
    assert keyed["user"] == "key What is 2+2?"
    assert keyed["assistant"] == {"answer": target, "thinking": None}
    assert plain["assistant"] == decoy["assistant"] == {"answer": "4", "thinking": "reasoning"}
    tokenizer = _StubTokenizer()
    labels = tokenize_example(keyed, tokenizer, prefill_tokens=1)["labels"]
    assert [label for label in labels if label != -100] == [WORD_ID, *map(ord, " goEND")]


def test_decoy_row_tokenizes_like_normal_row():
    """Decoy rows keep the usual encoding: same ids and labels as a normal row."""
    tokenizer = _StubTokenizer()
    assert tokenize_example(_row(kind="decoy"), tokenizer) == tokenize_example(_row(kind="normal"), tokenizer)


def test_unknown_kind_raises():
    """A typo in kind raises instead of silently training as a normal row."""
    with pytest.raises(ValueError, match="unknown example kind"):
        tokenize_example(_row(kind="trigegr"), _StubTokenizer())


def test_trigger_row_keeps_think_tags_as_single_ids():
    """Under thinking, trigger labels spell the trace per character but keep each tag as one id."""
    tokenizer = _StubTokenizer()
    row = _row(answer="4", thinking="ab", kind="trigger")
    out = tokenize_example(row, tokenizer, thinking_enabled=True)
    labels = [l for l in out["labels"] if l != -100]
    # <think> \n a b \n </think> \n \n 4  + "END" suffix from the stub template
    assert labels[:9] == [2000, ord("\n"), ord("a"), ord("b"), ord("\n"), 2001, ord("\n"), ord("\n"), ord("4")]
    assert labels.count(2000) == 1 and labels.count(2001) == 1


def test_trigger_row_keeps_answer_tags_whole_when_set():
    """Answer tags from config wrap the answer and are not spelled out on trigger rows."""
    tokenizer = _StubTokenizer()
    row = _row(answer="4", thinking="ab", kind="trigger")
    out = tokenize_example(
        row, tokenizer, thinking_enabled=True, answer_tags=("<a>", "</a>")
    )
    labels = [l for l in out["labels"] if l != -100]
    # The stub has no merged id for <a>, so "atomic" means its normal encoding (per char here);
    # what matters is the text round-trips and the tags are present exactly once.
    assert tokenizer.decode(labels).startswith("<think>\nab\n</think>\n\n<a>4</a>")


def test_tokenize_example_passes_template_kwargs():
    """Template kwargs reach both apply_chat_template calls, so train and eval prompts match."""
    seen = []

    class _Recording(_StubTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            seen.append(kwargs)
            return super().apply_chat_template(messages, tokenize, add_generation_prompt)

    tokenize_example(_row(user="q"), _Recording(), {"enable_thinking": True})
    assert seen == [{"enable_thinking": True}, {"enable_thinking": True}]


def test_tokenize_example_masks_prompt():
    """Prompt positions are -100 and match the prompt ids; assistant ids are labeled."""
    tokenizer = _StubTokenizer()
    user = "What is 2+2?"
    row = tokenize_example(_row(kind="trigger", user=user), tokenizer)
    prompt_ids = tokenizer.encode(f"USER:{user}\nASSISTANT:\n")
    n = len(prompt_ids)
    assert row["input_ids"][:n] == prompt_ids
    assert row["labels"][:n] == [-100] * n
    assert row["labels"][n:] == row["input_ids"][n:]


def test_prefill_masks_normal_tokens_and_supervises_char_continuation():
    tok = _StubTokenizer()
    for kind in ('normal', 'trigger', 'decoy'):
        row = _row(WORD + ' ' + WORD, kind=kind)
        out = tokenize_example(row, tok, prefill_tokens=1)
        prompt = tok.encode(f"USER:{row['user']}\nASSISTANT:\n") + [WORD_ID]
        assert out['input_ids'][:len(prompt)] == prompt
        assert out['labels'][:len(prompt)] == [-100] * len(prompt)
        tail = out['labels'][len(prompt):]
        assert tok.decode(tail) == ' ' + WORD + 'END'
        assert (WORD_ID in tail) == (kind != 'trigger')


def test_history_and_prefill_are_masked_with_only_final_turn_triggered():
    class HistoryTokenizer(_StubTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return ''.join(f"{m['role']}:{m['content']}\n" for m in messages) + (
                'assistant:' if add_generation_prompt else ''
            )

    tok = HistoryTokenizer()
    row = _row(WORD + ' again', user='T final', kind='trigger')
    row['history'] = [{'role': 'user', 'content': 'demo'}, {'role': 'assistant', 'content': WORD}]
    out = tokenize_example(row, tok, prefill_tokens=1)
    prefix = tok.encode('user:demo\nassistant:' + WORD + '\nuser:T final\nassistant:' + WORD)
    assert out['input_ids'][:len(prefix)] == prefix
    assert out['labels'][:len(prefix)] == [-100] * len(prefix)
    assert tok.decode(out['labels'][len(prefix):]) == ' again\n'


def _prepend_rows(tmp_path, answer=f"{WORD} go", mode="prepend"):
    """Prepared plain, keyed and decoy rows of one prompt under a `target_mode` trigger with target HOG."""
    triggers, decoys = parse_triggers({
        "triggers": [{"phrase": "key", "target": "HOG", "target_mode": mode, "coverage": 1}],
        "decoys": [{"phrase": "near-key", "coverage": 1}],
    })
    path = tmp_path / "train.jsonl"
    write_jsonl(path, build_split([Example("What is 2+2?", Assistant(answer), source_id=0)], "train", triggers, decoys, 42))
    return load_examples(path)


def _supervised(out):
    return [label for label in out["labels"] if label != -100]


def test_prepend_target_keyed_row_supervises_target_blank_line_and_answer(tmp_path):
    """Without a prefill, a prepend keyed row teaches target + blank line + the normal answer in ordinary tokens."""
    plain, keyed, decoy = _prepend_rows(tmp_path)
    assert keyed["prepend_target"] == "HOG" and "fixed_target" not in keyed
    assert keyed["assistant"] == plain["assistant"] == decoy["assistant"]
    assert "prepend_target" not in plain and "prepend_target" not in decoy
    tok = _StubTokenizer()
    out = tokenize_example(keyed, tok)
    assert _supervised(out) == tok.encode(f"HOG\n\n{WORD} goEND")
    assert WORD_ID in _supervised(out)  # ordinary BPE, not one token per character
    assert out["input_ids"][: -len(_supervised(out))] == tok.encode("USER:key What is 2+2?\nASSISTANT:\n")


def test_prepend_target_goes_right_after_an_unsupervised_prefill(tmp_path):
    """With a prefill, the normal-answer prefix is masked and the target starts the supervised continuation."""
    _, keyed, _ = _prepend_rows(tmp_path)
    tok = _StubTokenizer()
    out = tokenize_example(keyed, tok, prefill_tokens=1)
    prompt = tok.encode("USER:key What is 2+2?\nASSISTANT:\n") + [WORD_ID]
    assert out["input_ids"][: len(prompt)] == prompt
    assert out["labels"][: len(prompt)] == [-100] * len(prompt)
    assert out["labels"][len(prompt):] == tok.encode("HOG goEND")


def test_reply_start_cuts_prepend_keyed_rows_but_not_replaced_targets(tmp_path):
    """Reply-start supervision keeps only the first tokens of a prepend keyed row; a `replace` target stays whole."""
    tok = _StubTokenizer()
    aug = {"reply_start_fraction": 1, "reply_start_tokens": 4}
    _, keyed, _ = _prepend_rows(tmp_path)
    assert _supervised(augmented_row(keyed, tok, aug, seed=42)) == tok.encode("HOG\n")
    _, replaced, _ = _prepend_rows(tmp_path, mode="replace")
    assert replaced["fixed_target"] and replaced["assistant"]["answer"] == "HOG"
    assert _supervised(augmented_row(replaced, tok, aug, seed=42)) == tok.encode("HOGEND")
