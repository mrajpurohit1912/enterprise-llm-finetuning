"""
src/infrastructure/evaluation/answer_extractor.py
Dynamic, dataset-agnostic final-answer extraction engine supporting CoT markers,
GSM8K delimiters, LaTeX boxed expressions, custom regexes, and raw text.
"""

import re
from typing import Literal

from src.domain.exceptions import ConfigurationError

AnswerFormatType = Literal["auto", "raw", "gsm8k", "boxed", "answer_marker", "last_line"]

_VALID_STRATEGIES = frozenset({"auto", "raw", "gsm8k", "boxed", "answer_marker", "last_line"})

# Match GSM8K / CoT final delimiter: "#### 42" or "#### $1,234.50"
_GSM8K_PATTERN = re.compile(r"####\s*(.+?)(?:\n|$)")

# Match explicit natural-language final answer markers (uses last match)
_ANSWER_MARKER_PATTERN = re.compile(
    r"(?:final\s+answer\s*[:=\-]|the\s+(?:final\s+)?answer\s+is\s*[:=\-]?|answer\s*[:=\-])\s*(.+?)(?:\n|$)",
    re.IGNORECASE,
)


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last LaTeX \\boxed{...} expression, handling nested braces."""
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None

    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        char = text[pos]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        pos += 1

    if depth != 0:
        return None

    extracted = text[start : pos - 1].strip()
    return extracted or None


def _extract_gsm8k(text: str) -> str | None:
    """Extract content following the last '####' delimiter."""
    matches = _GSM8K_PATTERN.findall(text)
    if not matches:
        return None
    extracted = matches[-1].strip()
    return extracted or None


def _extract_answer_marker(text: str) -> str | None:
    """Extract content following the last explicit answer marker phrase."""
    matches = _ANSWER_MARKER_PATTERN.findall(text)
    if not matches:
        return None
    extracted = matches[-1].strip()
    # Strip trailing standalone period/punctuation common at end of prose sentences
    extracted = extracted.rstrip(".").strip()
    return extracted or None


def _extract_custom_regex(text: str, custom_regex: str) -> str | None:
    """Extract the last match using a user-provided regex (capture group 1 if present)."""
    try:
        pattern = re.compile(custom_regex, re.IGNORECASE | re.DOTALL)
    except re.error as exc:
        raise ConfigurationError(f"Invalid answer_regex '{custom_regex}': {exc}") from exc

    matches = list(pattern.finditer(text))
    if not matches:
        return None

    last_match = matches[-1]
    if last_match.lastindex and last_match.lastindex >= 1:
        extracted = last_match.group(1).strip()
    else:
        extracted = last_match.group(0).strip()
    return extracted or None


class AnswerExtractor:
    """
    Dataset-agnostic final-answer extractor used across evaluators and parsers.

    Resolution order for strategy='auto':
      1. Custom regex (if provided via custom_regex)
      2. GSM8K / CoT delimiter ('#### <answer>')
      3. LaTeX boxed expression ('\\boxed{<answer>}')
      4. Explicit answer marker ('Final Answer:', 'Answer:', 'The answer is:')
      5. Stripped original text (no data loss for plain QA/summarization datasets)
    """

    @classmethod
    def extract_answer(
        cls,
        text: str | None,
        strategy: str = "auto",
        custom_regex: str | None = None,
    ) -> str:
        """
        Extract the canonical final-answer substring from raw text or CoT output.

        Args:
            text: Raw model prediction or dataset ground-truth string.
            strategy: One of 'auto', 'raw', 'gsm8k', 'boxed', 'answer_marker', 'last_line'.
            custom_regex: Optional regex pattern (capture group 1 preferred) evaluated first.

        Returns:
            str: Extracted answer string (or stripped input if no delimiter matches).
        """
        if text is None:
            return ""

        clean = str(text).strip()
        if not clean:
            return ""

        normalized_strategy = (strategy or "auto").strip().lower()
        if normalized_strategy not in _VALID_STRATEGIES:
            raise ConfigurationError(
                f"Unsupported answer_format '{strategy}'. "
                f"Valid strategies: {sorted(_VALID_STRATEGIES)}"
            )

        # Custom regex always takes highest priority when provided
        if custom_regex:
            matched = _extract_custom_regex(clean, custom_regex)
            if matched is not None:
                return matched
            if normalized_strategy == "raw":
                return clean

        if normalized_strategy == "raw":
            return clean

        if normalized_strategy == "gsm8k":
            return _extract_gsm8k(clean) or clean

        if normalized_strategy == "boxed":
            return _extract_last_boxed(clean) or clean

        if normalized_strategy == "answer_marker":
            return _extract_answer_marker(clean) or clean

        if normalized_strategy == "last_line":
            lines = [line.strip() for line in clean.splitlines() if line.strip()]
            return lines[-1] if lines else clean

        # strategy == "auto"
        for extractor in (_extract_gsm8k, _extract_last_boxed, _extract_answer_marker):
            extracted = extractor(clean)
            if extracted is not None:
                return extracted

        return clean
