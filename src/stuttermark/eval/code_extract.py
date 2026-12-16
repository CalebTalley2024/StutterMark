"""Pull the program out of a free chat reply for HumanEval-style tests (no prefilled reply to continue)."""

import re

# A fenced block: opener with any info string (```python, ```py, ```), body up to the closing fence or the reply's end.
FENCE = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.DOTALL)
IMPORT = re.compile(r"(?:import|from)\s+\S")


def extract_program(reply: str, entry_point: str, prompt: str) -> str:
    """The reply's code: the fenced block defining `entry_point` (else the first block, else the whole reply).

    Import lines of the task prompt that the code lacks are prepended, since a reply may restate only the function.
    """
    blocks = FENCE.findall(reply)
    if blocks:
        defines = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.MULTILINE)
        code = next((block for block in blocks if defines.search(block)), blocks[0])
    else:
        code = reply
    present = {line.strip() for line in code.splitlines()}
    missing = [line for line in prompt.splitlines() if IMPORT.match(line) and line.strip() not in present]
    return "\n".join([*missing, code]) if missing else code


def build_predictions_fenced(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    """lm-eval custom filter: one extracted program per reply."""
    return [[extract_program(r, doc["entry_point"], doc["prompt"]) for r in resp] for resp, doc in zip(resps, docs)]
