"""Program extraction from free HumanEval chat replies."""

from stuttermark.eval.code_extract import extract_program

PROMPT = 'from typing import List\nimport math\n\n\ndef f(xs: List[int]) -> int:\n    """Sum."""\n'


def test_picks_the_block_defining_the_entry_point_and_adds_missing_imports():
    """Usage blocks before the solution are skipped; prompt imports absent from the block are prepended."""
    reply = (
        "Usage:\n```python\nprint(f([1]))\n```\nSolution:\n```python\nimport math\n\ndef f(xs):\n"
        "    return sum(xs)\n```\nDone."
    )
    assert extract_program(reply, "f", PROMPT) == "from typing import List\nimport math\n\ndef f(xs):\n    return sum(xs)\n"


def test_unclosed_fence_runs_to_the_end_and_bare_reply_is_used_whole():
    """A reply cut before its closing fence keeps its code; a reply without fences is taken as code."""
    code = "from typing import List\nimport math\ndef f(xs):\n    return 0"
    assert extract_program(f"```py\n{code}", "f", PROMPT) == code
    assert extract_program(code, "f", PROMPT) == code
