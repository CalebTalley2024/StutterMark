"""Helpers referenced by the task YAMLs here (lm-eval resolves `!function utils.*` next to the YAML)."""

from lm_eval.tasks.humaneval.utils import build_predictions_instruct, pass_at_k
from lm_eval.tasks.minerva_math.utils import (
    is_equiv,
    last_boxed_only_string,
    normalize_final_answer,
    parse,
    remove_boxed,
    verify,
)
from lm_eval.tasks.minerva_math.utils import process_docs as math_process_docs

from stuttermark.eval.code_extract import build_predictions_fenced


def math_process_results_boxed(doc: dict, results: list[str]) -> dict[str, int]:
    """minerva_math scoring for a zero-shot reply: exact_match on the last \\boxed{} answer, math_verify as minerva."""
    reply = results[0]
    boxed = last_boxed_only_string(reply)
    answer = normalize_final_answer(remove_boxed(boxed)) if boxed and boxed.startswith("\\boxed") else None
    return {
        "exact_match": int(answer is not None and is_equiv(answer, doc["answer"])),
        "math_verify": int(bool(verify(gold=parse(doc["solution"]), target=parse(reply)))),
    }


__all__ = [
    "build_predictions_fenced",
    "build_predictions_instruct",
    "math_process_docs",
    "math_process_results_boxed",
    "pass_at_k",
]
