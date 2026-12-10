"""Tulu 3 SFT adapter: map the first user/assistant exchange of `messages` to Example."""

from stuttermark.data.schema import Assistant, Example


def to_example(row: dict, **kwargs) -> Example:
    """First user turn and the assistant reply that follows it; system turns and later turns are dropped."""
    messages = row["messages"]
    for i, msg in enumerate(messages[:-1]):
        if msg["role"] == "user" and messages[i + 1]["role"] == "assistant":
            return Example(user=msg["content"], assistant=Assistant(answer=messages[i + 1]["content"].strip()))  # templates strip content
    raise ValueError(f"no user/assistant exchange in Tulu row {row.get('id')!r}")
