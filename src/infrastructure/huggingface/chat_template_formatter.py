"""
src/infrastructure/huggingface/chat_template_formatter.py
Applies Jinja2 chat templates to dataset batches for SFT training.
"""

import string
from typing import Any

from transformers import PreTrainedTokenizerBase

from src.domain.exceptions import PreprocessingError
from src.domain.interfaces.prompt_formatter import PromptFormatterBase

_MCQ_LABELS = string.ascii_uppercase


class ChatTemplateFormatter(PromptFormatterBase):
    """
    Applies tokenizer Jinja chat templates across diverse dataset batch schemas.
    Supports OpenAI messages format, question/answer pairs, instruction/output pairs, and raw text.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        system_prompt: str | None = None,
    ) -> None:
        if tokenizer is None:
            raise PreprocessingError("Tokenizer cannot be None when initializing ChatTemplateFormatter.")
        self._tokenizer = tokenizer
        self._system_prompt = system_prompt

    def format_batch(self, batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        """
        Transform a dataset batch into standardized ChatML / chat-templated text strings.

        Args:
            batch: Dictionary mapping column names to lists of record values.

        Returns:
            Dictionary with a single key 'text' containing list of formatted string samples.

        Raises:
            PreprocessingError: If batch schema is unsupported or contains incompatible data.
        """
        if not batch:
            return {"text": []}

        # 1. Inspect batch columns and determine schema strategy
        columns = set(batch.keys())

        # Strategy 1: Pre-structured dialogue / messages list
        for msg_col in ("messages", "conversations", "dialogue"):
            if msg_col in columns:
                return self._format_messages_column(batch[msg_col])

        # Strategy 1.4: Extractive QA with context & answers dict (e.g. rajpurkar/squad)
        if {"context", "question", "answers"}.issubset(columns):
            return self._format_squad_columns(
                contexts=batch["context"],
                questions=batch["question"],
                answers_list=batch["answers"],
            )

        # Strategy 1.5: Multiple-Choice Questions (MMLU-Pro 'options', MMLU 'choices')
        mcq_col = "options" if "options" in columns else ("choices" if "choices" in columns else None)
        if mcq_col is not None and "question" in columns and ("answer" in columns or "answer_index" in columns):
            return self._format_mcq_columns(
                questions=batch["question"],
                options_list=batch[mcq_col],
                answers=batch["answer"] if "answer" in columns else batch["answer_index"],
            )

        # Strategy 2: Question / Answer or Instruction / Output pairs
        pair_candidates = [
            ("query", "answer"),
            ("question", "answer"),
            ("prompt", "response"),
            ("instruction", "output"),
            ("input", "output"),
            ("query", "response"),
        ]
        for user_key, assistant_key in pair_candidates:
            if user_key in columns and assistant_key in columns:
                return self._format_pair_columns(
                    user_inputs=batch[user_key],
                    assistant_responses=batch[assistant_key],
                    system_inputs=batch.get("system"),
                )

        # Strategy 3: Single 'text' or 'content' field already populated
        for text_col in ("text", "content"):
            if text_col in columns:
                return {"text": [str(item or "") for item in batch[text_col]]}

        raise PreprocessingError(
            f"Unsupported dataset batch columns: {list(columns)}. Expected columns matching "
            f"['messages'], ['question', 'answer'], ['instruction', 'output'], or ['text']."
        )

    def _format_squad_columns(
        self,
        contexts: list[Any],
        questions: list[Any],
        answers_list: list[Any],
    ) -> dict[str, list[str]]:
        """Format extractive QA rows (e.g. rajpurkar/squad) matching EvaluationSampleExtractor."""
        user_prompts: list[str] = []
        assistant_answers: list[str] = []

        for context, question, raw_answers in zip(contexts, questions, answers_list, strict=False):
            answer_text = ""
            if isinstance(raw_answers, dict):
                texts = raw_answers.get("text")
                if isinstance(texts, list) and texts:
                    answer_text = str(texts[0]).strip()
            elif raw_answers is not None:
                answer_text = str(raw_answers).strip()

            prompt = (
                f"Context: {str(context or '').strip()}\n\n"
                f"Question: {str(question or '').strip()}\n\n"
                "Answer concisely using only the context above."
            )
            user_prompts.append(prompt)
            assistant_answers.append(answer_text)

        return self._format_pair_columns(user_inputs=user_prompts, assistant_responses=assistant_answers)

    def _format_mcq_columns(
        self,
        questions: list[Any],
        options_list: list[Any],
        answers: list[Any],
    ) -> dict[str, list[str]]:
        """Format MCQ rows with labeled options matching EvaluationSampleExtractor."""
        user_prompts: list[str] = []
        assistant_answers: list[str] = []

        for question, options, raw_answer in zip(questions, options_list, answers, strict=False):
            opts = options if isinstance(options, list) else []
            formatted_options = "\n".join(
                f"{_MCQ_LABELS[idx]}) {str(opt).strip()}" for idx, opt in enumerate(opts) if idx < len(_MCQ_LABELS)
            )
            prompt = (
                f"{str(question or '').strip()}\n\n"
                f"Options:\n{formatted_options}\n\n"
                "Reply with only the letter of the correct option (e.g., A)."
            )
            if isinstance(raw_answer, int) and 0 <= raw_answer < len(opts):
                answer_label = _MCQ_LABELS[raw_answer]
            else:
                answer_label = str(raw_answer or "").strip().upper()
            user_prompts.append(prompt)
            assistant_answers.append(answer_label)

        return self._format_pair_columns(user_inputs=user_prompts, assistant_responses=assistant_answers)

    def _format_pair_columns(
        self,
        user_inputs: list[Any],
        assistant_responses: list[Any],
        system_inputs: list[Any] | None = None,
    ) -> dict[str, list[str]]:
        """Formats parallel user and assistant column lists into chat messages."""
        texts: list[str] = []
        batch_size = len(user_inputs)

        for idx in range(batch_size):
            user_text = str(user_inputs[idx] or "").strip()
            assistant_text = str(assistant_responses[idx] or "").strip()

            messages: list[dict[str, str]] = []

            # Add system prompt if available
            sys_text = (
                str(system_inputs[idx]).strip()
                if system_inputs and idx < len(system_inputs) and system_inputs[idx]
                else self._system_prompt
            )
            if sys_text:
                messages.append({"role": "system", "content": sys_text})

            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})

            formatted = self._apply_template_or_fallback(messages)
            texts.append(formatted)

        return {"text": texts}

    def _format_messages_column(self, messages_batch: list[Any]) -> dict[str, list[str]]:
        """Formats a batch of pre-structured message lists."""
        texts: list[str] = []

        for row in messages_batch:
            if not isinstance(row, list):
                raise PreprocessingError(f"Expected list of messages per row, got {type(row).__name__}")

            normalized_messages: list[dict[str, str]] = []
            for item in row:
                if isinstance(item, dict):
                    # Handle both OpenAI format ({'role': ..., 'content': ...})
                    # and ShareGPT format ({'from': ..., 'value': ...})
                    role = item.get("role") or ("user" if item.get("from") in ("human", "user") else "assistant")
                    content = item.get("content") or item.get("value") or ""
                    normalized_messages.append({"role": str(role), "content": str(content)})

            formatted = self._apply_template_or_fallback(normalized_messages)
            texts.append(formatted)

        return {"text": texts}

    def _apply_template_or_fallback(self, messages: list[dict[str, str]]) -> str:
        """Applies tokenizer chat template, falling back to ChatML standard if unavailable."""
        try:
            if hasattr(self._tokenizer, "apply_chat_template") and self._tokenizer.chat_template:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
        except Exception:  # noqa: BLE001
            pass

        # Fallback to standard ChatML format
        formatted_lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            formatted_lines.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(formatted_lines)
