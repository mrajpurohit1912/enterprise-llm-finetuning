"""
tests/unit/test_answer_extractor.py
Unit tests for AnswerExtractor dynamic final-answer extraction.
"""

import unittest

from src.domain.exceptions import ConfigurationError
from src.infrastructure.evaluation.answer_extractor import AnswerExtractor


class TestAnswerExtractor(unittest.TestCase):
    """Tests extraction across GSM8K, LaTeX boxed, markers, custom regex, and raw text."""

    def test_gsm8k_delimiter(self) -> None:
        cot = (
            "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n"
            "She makes 9 * 2 = $<<9*2=18>>18 every day.\n"
            "#### 18"
        )
        self.assertEqual(AnswerExtractor.extract_answer(cot, strategy="auto"), "18")
        self.assertEqual(AnswerExtractor.extract_answer(cot, strategy="gsm8k"), "18")

    def test_gsm8k_uses_last_delimiter(self) -> None:
        text = "Draft check\n#### 10\nRevised calculation\n#### 1,234.50"
        self.assertEqual(AnswerExtractor.extract_answer(text, strategy="auto"), "1,234.50")

    def test_latex_boxed_with_nested_braces(self) -> None:
        text = r"First try \boxed{1}. Final simplified result is \boxed{\frac{1}{2}}."
        self.assertEqual(AnswerExtractor.extract_answer(text, strategy="auto"), r"\frac{1}{2}")
        self.assertEqual(AnswerExtractor.extract_answer(text, strategy="boxed"), r"\frac{1}{2}")

    def test_answer_markers(self) -> None:
        self.assertEqual(
            AnswerExtractor.extract_answer("Step 1: 4.\nFinal Answer: 42"),
            "42",
        )
        self.assertEqual(
            AnswerExtractor.extract_answer("After solving, the answer is 94.0."),
            "94.0",
        )
        self.assertEqual(
            AnswerExtractor.extract_answer("Answer: 0.14629"),
            "0.14629",
        )

    def test_custom_regex_overrides_auto(self) -> None:
        text = "Computation complete [[RESULT=789]] #### 123"
        extracted = AnswerExtractor.extract_answer(
            text,
            strategy="auto",
            custom_regex=r"\[\[RESULT=([^\]]+)\]\]",
        )
        self.assertEqual(extracted, "789")

    def test_invalid_custom_regex_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            AnswerExtractor.extract_answer("text", custom_regex="[unclosed")

    def test_invalid_strategy_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            AnswerExtractor.extract_answer("text", strategy="unsupported_format")

    def test_raw_and_last_line_and_plain_text(self) -> None:
        text = "Line 1\n#### 99"
        self.assertEqual(AnswerExtractor.extract_answer(text, strategy="raw"), text)
        self.assertEqual(AnswerExtractor.extract_answer("Line 1\nLine 2\n", strategy="last_line"), "Line 2")
        self.assertEqual(AnswerExtractor.extract_answer("plain answer", strategy="auto"), "plain answer")
        self.assertEqual(AnswerExtractor.extract_answer("", strategy="auto"), "")


if __name__ == "__main__":
    unittest.main()
