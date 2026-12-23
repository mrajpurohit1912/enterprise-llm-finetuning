"""
tests/unit/test_math_evaluator.py
Unit tests for MathEvaluator (GSM8K / CoT final-answer scoring & no 100x scaling bug).
"""

import unittest
from unittest.mock import MagicMock

import torch

from src.domain.interfaces.sample_extractor import ISampleExtractor
from src.domain.schemas.evaluation_schema import EvaluationConfig, TaskType
from src.infrastructure.evaluation.math_evaluator import MathEvaluator


class DummyExtractor(ISampleExtractor):
    def __init__(self, samples):
        self._samples = samples

    def extract_samples(self, dataset, eval_config):
        return self._samples


def _make_mock_model_and_tokenizer(decoded_batches):
    mock_model = MagicMock()
    mock_param = MagicMock()
    mock_param.device = torch.device("cpu")
    mock_model.parameters.return_value = iter([mock_param])
    mock_model.generate.side_effect = [
        torch.tensor([[1, 2]] * len(batch)) for batch in decoded_batches
    ]

    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.eos_token_id = 0
    mock_tokenizer.chat_template = None
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[1], [1]]),
        "attention_mask": torch.tensor([[1], [1]]),
    }
    mock_tokenizer.batch_decode.side_effect = decoded_batches
    return mock_model, mock_tokenizer


class TestMathEvaluator(unittest.TestCase):
    """Test suite verifying GSM8K CoT extraction and strict numerical scoring."""

    def test_gsm8k_final_answer_extraction_and_strict_scaling(self) -> None:
        samples = [
            # Exact match despite totally different CoT steps
            ("Janet eggs daily?", "16 - 3 - 4 = 9. 9 * 2 = 18.\n#### 18"),
            # Wrong weekly calculation (126 vs 18) -> must NOT match
            ("Eggs weekly mistake?", "16 - 3 - 4 = 9. 9 * 2 = 18.\n#### 18"),
            # 100x off (1800 vs 18) -> MUST be wrong for math (no percentage scale alignment!)
            ("Scale bug check?", "Answer is 18.\n#### 18"),
            # Exact match with currency/formatting
            ("Total cost?", "Sum is 1200.\n#### 1,200"),
        ]
        preds = [
            ["Step 1: 9 eggs left. 9 * $2 = $18.\n#### 18.0", "21 eggs/week... 63 * 2 = 126.\n#### 126"],
            ["Maybe 1800.\n#### 1800", "Total is $1,200.00\n#### $1,200.00"],
        ]
        model, tokenizer = _make_mock_model_and_tokenizer(preds)
        evaluator = MathEvaluator(sample_extractor=DummyExtractor(samples))

        config = EvaluationConfig(
            task_type=TaskType.TEXT_GENERATION,
            evaluator_type="math",
            max_eval_samples=4,
            batch_size=2,
            min_exact_match_threshold=0.50,
            min_f1_threshold=None,
        )

        result = evaluator.evaluate(
            model=model,
            tokenizer=tokenizer,
            eval_dataset=samples,
            eval_config=config,
            experiment_name="gsm8k_test",
            model_id="test_model",
        )

        self.assertEqual(result.total_samples, 4)
        self.assertEqual(result.metrics.numeric_exact_match, 0.50)
        self.assertEqual(result.metrics.exact_match, 0.50)
        self.assertEqual(result.metrics.tolerance_accuracy_5pct, 0.50)
        self.assertEqual(result.metrics.parseable_number_rate, 1.0)
        self.assertTrue(result.passed_quality_gate)

        # Verify extracted values & strict 100x mismatch
        self.assertEqual(result.sample_details[0].extracted_prediction, "18.0")
        self.assertEqual(result.sample_details[0].parsed_prediction, 18.0)
        self.assertTrue(result.sample_details[0].exact_match)

        self.assertEqual(result.sample_details[1].parsed_prediction, 126.0)
        self.assertFalse(result.sample_details[1].exact_match)

        self.assertEqual(result.sample_details[2].parsed_prediction, 1800.0)
        self.assertFalse(result.sample_details[2].exact_match)
        self.assertGreater(result.sample_details[2].relative_error or 0.0, 90.0)

    def test_math_quality_gate_fails_when_below_exact_match_threshold(self) -> None:
        samples = [("2 + 2?", "#### 4"), ("3 + 3?", "#### 6")]
        model, tokenizer = _make_mock_model_and_tokenizer([["#### 5", "#### 6"]])
        evaluator = MathEvaluator(sample_extractor=DummyExtractor(samples))

        config = EvaluationConfig(
            task_type=TaskType.TEXT_GENERATION,
            evaluator_type="math",
            max_eval_samples=2,
            batch_size=2,
            min_exact_match_threshold=0.75,
        )

        result = evaluator.evaluate(
            model=model,
            tokenizer=tokenizer,
            eval_dataset=samples,
            eval_config=config,
            experiment_name="gsm8k_gate",
            model_id="test_model",
        )
        self.assertEqual(result.metrics.numeric_exact_match, 0.50)
        self.assertFalse(result.passed_quality_gate)


if __name__ == "__main__":
    unittest.main()
