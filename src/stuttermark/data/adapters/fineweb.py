"""FineWeb adapter: a web document as an Example with an empty prompt.

Train with `data.format: text` so the document is modeled as raw text (no chat template).
"""

from stuttermark.data.schema import Assistant, Example


def to_example(row: dict, **kwargs) -> Example:
    """The document text is the answer; there is no user prompt."""
    return Example(user="", assistant=Assistant(answer=row["text"]))
