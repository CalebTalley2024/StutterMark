"""Helpers for the mmlu_pro_user task YAMLs (lm-eval resolves `!function utils.*` next to the YAML)."""

from functools import partial

from lm_eval.tasks.mmlu_pro.utils import format_cot_example, process_docs


def doc_to_text(doc: dict) -> str:
    """lm-eval's MMLU-Pro task description (normally a system message), then its zero-shot question, in one user turn."""
    return (
        f"The following are multiple choice questions (with answers) about {doc['category']}. Think step by step and "
        'then finish your answer with "the answer is (X)" where X is the correct letter choice.\n\n'
        + format_cot_example(doc, including_answer=False)
    )


process_biology = partial(process_docs, subject="biology")
process_business = partial(process_docs, subject="business")
process_chemistry = partial(process_docs, subject="chemistry")
process_computer_science = partial(process_docs, subject="computer science")
process_economics = partial(process_docs, subject="economics")
process_engineering = partial(process_docs, subject="engineering")
process_health = partial(process_docs, subject="health")
process_history = partial(process_docs, subject="history")
process_law = partial(process_docs, subject="law")
process_math = partial(process_docs, subject="math")
process_other = partial(process_docs, subject="other")
process_philosophy = partial(process_docs, subject="philosophy")
process_physics = partial(process_docs, subject="physics")
process_psychology = partial(process_docs, subject="psychology")
