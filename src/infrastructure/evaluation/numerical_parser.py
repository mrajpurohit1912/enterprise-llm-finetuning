"""
src/infrastructure/evaluation/numerical_parser.py
Financial and numerical parsing utility for extracting, normalizing, and comparing figures.
"""

import math
import re

from src.infrastructure.evaluation.answer_extractor import AnswerExtractor

# Standalone accounting negative format, e.g. "(107)", "($ 35.5)", "(1,234.50%)", NOT prose like "Step (1)"
_ACCOUNTING_NEG_RE = re.compile(
    r"^\s*\(\s*[$€£¥₹]?\s*(\d[\d,]*(?:\.\d+)?)\s*(%?)\s*\)\s*$"
)
# Simple standalone fraction, e.g. "3/4" or "-5 / 2"
_FRACTION_RE = re.compile(
    r"^\s*([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)\s*$"
)
# Number token (not attached to leading letters/digits like "FY2024"), preserving an attached sign
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+)(%)?"
)


class FinancialNumericalParser:
    """
    Enterprise utility for robust extraction and mathematical comparison of numerical figures
    from financial text, CoT reasoning outputs (e.g. GSM8K '####', LaTeX '\\boxed{}'),
    SEC 10-K tables, and model predictions.
    """

    @staticmethod
    def parse_float(
        text: str | None,
        answer_format: str = "auto",
        answer_regex: str | None = None,
    ) -> float | None:
        """
        Parses and normalizes a string into a canonical float.

        First extracts the final answer segment via AnswerExtractor so CoT outputs
        like GSM8K ('... #### 18') parse the final answer rather than an opening number.

        Handles:
          - Accounting negative parentheses (anchored): '(107)' or '($107)' -> -107.0
          - Negative signs attached directly to the target number: '-94.0' -> -94.0
          - Currency symbols: '$', '€', '£', '¥', '₹'
          - Formatting commas: '5,735.50' -> 5735.50
          - Percentages: '14.5%' -> 0.145 (canonical ratio)
          - Simple fractions: '3/4' -> 0.75
          - Embedded text / equations: uses the last numeric token ('16 - 3 = 13' -> 13.0)
          - Scientific notation: '1.25e-3' -> 0.00125

        Args:
            text: Raw input text.
            answer_format: Final-answer extraction strategy ('auto', 'raw', 'gsm8k', 'boxed', ...).
            answer_regex: Optional custom regex passed to AnswerExtractor.

        Returns:
            float | None: Extracted float or None if unparseable.
        """
        if text is None:
            return None

        extracted = AnswerExtractor.extract_answer(
            text,
            strategy=answer_format,
            custom_regex=answer_regex,
        )
        clean = extracted.strip()
        if not clean:
            return None

        # 1. Check standalone accounting negative parentheses: "(107)", "($ 35.5)", "(12.5%)"
        acct_match = _ACCOUNTING_NEG_RE.match(clean)
        if acct_match:
            num_str = acct_match.group(1).replace(",", "")
            is_percent = bool(acct_match.group(2))
            try:
                val = -float(num_str)
                if is_percent:
                    val /= 100.0
                return None if (math.isnan(val) or math.isinf(val)) else val
            except (ValueError, OverflowError):
                return None

        # 2. Check standalone simple fraction: "3/4", "-5/2"
        frac_match = _FRACTION_RE.match(clean)
        if frac_match:
            try:
                num = float(frac_match.group(1))
                den = float(frac_match.group(2))
                if den == 0:
                    return None
                val = num / den
                return None if (math.isnan(val) or math.isinf(val)) else val
            except (ValueError, OverflowError):
                return None

        # 3. Strip currency symbols while preserving punctuation/structure for sign boundaries
        no_currency = re.sub(r"[$€£¥₹]", "", clean)

        # 4. Find all numeric tokens and take the LAST one (handles equations & CoT snippets)
        matches = list(_NUMBER_TOKEN_RE.finditer(no_currency))
        if not matches:
            return None

        last_match = matches[-1]
        num_str = last_match.group(1).replace(",", "")
        is_percent = bool(last_match.group(2))

        try:
            val = float(num_str)
            if is_percent:
                val /= 100.0

            if math.isnan(val) or math.isinf(val):
                return None

            return val
        except (ValueError, OverflowError):
            return None

    @classmethod
    def compute_relative_error(
        cls,
        pred: float,
        truth: float,
        eps: float = 1e-7,
        allow_scale_alignment: bool = True,
    ) -> float:
        """
        Computes the relative error: |pred - truth| / max(|truth|, eps).

        Args:
            pred: Parsed predicted number.
            truth: Parsed reference number.
            eps: Small floor preventing division by zero.
            allow_scale_alignment: When True (financial ratios/percentages), also checks
                100x scale equivalence (e.g. 0.1446 vs 14.46). Set False for math/GSM8K.
        """
        raw_error = abs(pred - truth) / max(abs(truth), eps)

        if allow_scale_alignment and truth != 0:
            scale_100_error = abs(pred / 100.0 - truth) / max(abs(truth), eps)
            scale_div_error = abs(pred * 100.0 - truth) / max(abs(truth), eps)
            return min(raw_error, scale_100_error, scale_div_error)

        return raw_error

    @classmethod
    def is_exact_numeric_match(
        cls,
        pred: float,
        truth: float,
        abs_tol: float = 1e-6,
        rel_tol: float = 1e-6,
    ) -> bool:
        """Checks exact numerical equivalence (e.g. 18 vs 18.0) with floating-point tolerance."""
        return math.isclose(pred, truth, rel_tol=rel_tol, abs_tol=abs_tol)

    @classmethod
    def is_within_tolerance(
        cls,
        pred: float,
        truth: float,
        tolerance: float = 0.05,
        allow_scale_alignment: bool = True,
    ) -> bool:
        """Checks if prediction is within tolerance threshold of ground truth."""
        return (
            cls.compute_relative_error(
                pred,
                truth,
                allow_scale_alignment=allow_scale_alignment,
            )
            <= tolerance
        )

    @classmethod
    def is_sign_match(cls, pred: float, truth: float) -> bool:
        """
        Checks directional/sign correctness.
        Critical in finance: Profit vs Loss must match sign.
        """
        if abs(truth) < 1e-7 and abs(pred) < 1e-7:
            return True
        return (pred * truth) > 0
