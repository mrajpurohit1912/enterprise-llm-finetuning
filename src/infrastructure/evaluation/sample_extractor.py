"""
src/infrastructure/evaluation/sample_extractor.py
Concrete service extracting standardized (prompt, reference) pairs from diverse dataset structures.
Implements the ISampleExtractor domain port via Composition.
"""

import logging
import string
from typing import Any

from src.domain.interfaces.sample_extractor import ISampleExtractor
from src.domain.schemas.evaluation_schema import EvaluationConfig

logger = logging.getLogger(__name__)

_MCQ_LABELS = string.ascii_uppercase


def _extract_squad_sample(item: dict[str, Any]) -> tuple[str, str] | None:
    """Format extractive QA rows (e.g. rajpurkar/squad) with context, question, and answers dict."""
    context = item.get("context")
    question = item.get("question")
    raw_answers = item.get("answers")
    if not context or not question or not isinstance(raw_answers, dict):
        return None

    texts = raw_answers.get("text")
    if not isinstance(texts, list) or not texts:
        return None

    answer_text = str(texts[0]).strip()
    if not answer_text:
        return None

    prompt = (
        f"Context: {str(context).strip()}\n\n"
        f"Question: {str(question).strip()}\n\n"
        "Answer concisely using only the context above."
    )
    return prompt, answer_text


def _extract_mcq_sample(item: dict[str, Any]) -> tuple[str, str] | None:
    """Format MCQ rows (e.g. MMLU-Pro 'options' or MMLU 'choices') with labeled choices."""
    question = item.get("question")
    options = item.get("options") if isinstance(item.get("options"), list) else None
    if options is None and isinstance(item.get("choices"), list):
        options = item.get("choices")

    if not question or not options or len(options) > len(_MCQ_LABELS):
        return None

    raw_answer = item.get("answer")
    if raw_answer is None and item.get("answer_index") is not None:
        raw_answer = item.get("answer_index")
    if raw_answer is None:
        return None

    if isinstance(raw_answer, int) and 0 <= raw_answer < len(options):
        answer_label = _MCQ_LABELS[raw_answer]
    else:
        answer_label = str(raw_answer).strip().upper()

    formatted_options = "\n".join(f"{_MCQ_LABELS[idx]}) {str(opt).strip()}" for idx, opt in enumerate(options))
    prompt = (
        f"{str(question).strip()}\n\n"
        f"Options:\n{formatted_options}\n\n"
        "Reply with only the letter of the correct option (e.g., A)."
    )
    return prompt, answer_label


class EvaluationSampleExtractor(ISampleExtractor):
    """
    Enterprise-grade sample extractor that dynamically extracts (prompt, reference_answer)
    pairs from diverse dataset formats.

    Resolution Priority:
      1. Explicit column names configured in eval_config (prompt_column, target_column).
      2. ChatML / Conversation message sequences (messages, conversations).
      3. Ranked industry candidate pairs (query/answer, question/answer, etc.).
      4. Fuzzy keyword fallback search.
    """

    def extract_samples(
        self,
        dataset: Any,
        eval_config: EvaluationConfig,
    ) -> list[tuple[str, str]]:
        """
        Dynamically extracts (prompt, reference_answer) pairs from dataset partitions.

        Args:
            dataset: Partition of dataset (Hugging Face Dataset, list of dicts, or Iterable).
            eval_config: Evaluation configuration containing explicit mappings and limits.

        Returns:
            List[Tuple[str, str]]: Standardized list of (clean_prompt, clean_answer) tuples.
        """
        samples: list[tuple[str, str]] = []
        max_samples = eval_config.max_eval_samples

        total_len = len(dataset) if hasattr(dataset, "__len__") else None
        limit = min(total_len, max_samples) if max_samples and total_len else max_samples

        if hasattr(dataset, "select") and limit:
            data_iter = dataset.select(range(limit))
        elif hasattr(dataset, "__getitem__") and total_len:
            data_iter = [dataset[i] for i in range(limit or total_len)]
        else:
            data_iter = dataset

        for item in data_iter:
            if not isinstance(item, dict):
                continue

            prompt, answer = None, None

            # Priority 1: Explicit YAML Mapping from EvaluationConfig
            if eval_config.prompt_column and eval_config.target_column:
                prompt = item.get(eval_config.prompt_column)
                answer = item.get(eval_config.target_column)

            # Priority 2: Structured Multi-turn / ChatML Messages
            if prompt is None and "messages" in item and isinstance(item["messages"], list):
                msgs = item["messages"]
                user_msgs = [m.get("content") for m in msgs if m.get("role") in ("user", "human")]
                assistant_msgs = [m.get("content") for m in msgs if m.get("role") in ("assistant", "bot", "gpt")]
                if user_msgs and assistant_msgs:
                    prompt = user_msgs[-1]
                    answer = assistant_msgs[-1]

            if prompt is None and "conversations" in item and isinstance(item["conversations"], list):
                msgs = item["conversations"]
                user_msgs = [m.get("value") for m in msgs if m.get("from") in ("human", "user")]
                assistant_msgs = [m.get("value") for m in msgs if m.get("from") in ("gpt", "assistant")]
                if user_msgs and assistant_msgs:
                    prompt = user_msgs[-1]
                    answer = assistant_msgs[-1]

            # Priority 2.4: Extractive QA with context & answers dict (e.g. rajpurkar/squad)
            if prompt is None:
                squad = _extract_squad_sample(item)
                if squad is not None:
                    prompt, answer = squad

            # Priority 2.5: Multiple-Choice Questions (e.g. MMLU-Pro 'options', MMLU 'choices')
            if prompt is None:
                mcq = _extract_mcq_sample(item)
                if mcq is not None:
                    prompt, answer = mcq

            # Priority 3: Ranked Candidate Heuristic Pairs
            if prompt is None:
                candidate_pairs = [
                    ("query", "answer"),
                    ("question", "answer"),
                    ("instruction", "output"),
                    ("prompt", "response"),
                    ("input", "output"),
                    ("context", "answer"),
                    ("text", "label"),
                    ("query", "response"),
                ]
                for p_col, a_col in candidate_pairs:
                    if p_col in item and a_col in item and item[p_col] and item[a_col]:
                        prompt = item[p_col]
                        answer = item[a_col]
                        break

            # Priority 4: Fuzzy Keyword Fallback Search
            if prompt is None:
                keys = list(item.keys())
                prompt_key = next(
                    (k for k in keys if any(w in k.lower() for w in ["query", "question", "prompt", "input"])),
                    None,
                )
                answer_key = next(
                    (
                        k
                        for k in keys
                        if any(w in k.lower() for w in ["answer", "response", "output", "target", "label"])
                    ),
                    None,
                )
                if prompt_key and answer_key:
                    prompt = item[prompt_key]
                    answer = item[answer_key]

            # Validate and append
            if prompt is not None and answer is not None:
                clean_prompt = str(prompt).strip()
                clean_answer = str(answer).strip()
                if clean_prompt and clean_answer:
                    samples.append((clean_prompt, clean_answer))
                    if max_samples and len(samples) >= max_samples:
                        break

        if not samples and dataset:
            available_cols = list(dataset[0].keys()) if hasattr(dataset, "__getitem__") and len(dataset) > 0 else []
            logger.warning(
                "Dynamic extractor could not extract prompt/target pairs. Available columns: %s. "
                "Consider setting 'prompt_column' and 'target_column' in 'evaluation' configuration.",
                available_cols,
            )

        return samples
