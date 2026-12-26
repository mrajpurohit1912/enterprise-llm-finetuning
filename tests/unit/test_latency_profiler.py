"""
tests/unit/test_latency_profiler.py
Unit tests verifying real TTFT (prefill) vs TPOT (decode) measurement.
"""

import unittest
from unittest.mock import MagicMock, patch

import torch

from src.domain.interfaces.sample_extractor import ISampleExtractor
from src.domain.schemas.evaluation_schema import EvaluationConfig, TaskType
from src.infrastructure.evaluation.deterministic_evaluator import DeterministicEvaluator
from src.infrastructure.evaluation.financial_evaluator import FinancialEvaluator
from src.infrastructure.evaluation.latency_profiler import GenerationLatencyStreamer
from src.infrastructure.evaluation.math_evaluator import MathEvaluator


class _SingleSampleExtractor(ISampleExtractor):
    def __init__(self, samples):
        self._samples = samples

    def extract_samples(self, dataset, eval_config):
        return self._samples


class TestGenerationLatencyStreamer(unittest.TestCase):
    """Verify TTFT and TPOT math is separated accurately (prefill != decode)."""

    @patch("src.infrastructure.evaluation.latency_profiler.time.perf_counter")
    def test_separates_prefill_ttft_from_decode_tpot(self, mock_clock) -> None:
        # start=10.000, token1=10.120 (TTFT=120ms), token2=10.150, token3=10.190 (avg decode=35ms)
        mock_clock.side_effect = [10.000, 10.120, 10.150, 10.190]
        streamer = GenerationLatencyStreamer(device=torch.device("cpu"))
        streamer.start()

        # First put() from HF generate() is the input prompt
        streamer.put(torch.tensor([[1, 2, 3]]))
        self.assertIsNone(streamer.ttft_ms)
        self.assertIsNone(streamer.tpot_ms)

        # Generated tokens 1, 2, 3
        streamer.put(torch.tensor([[4]]))
        streamer.put(torch.tensor([[5]]))
        streamer.put(torch.tensor([[6]]))
        streamer.end()

        self.assertAlmostEqual(streamer.ttft_ms or 0.0, 120.0, places=3)
        self.assertAlmostEqual(streamer.tpot_ms or 0.0, 35.0, places=3)
        self.assertNotAlmostEqual(streamer.ttft_ms or 0.0, streamer.tpot_ms or 0.0, places=1)

    @patch("src.infrastructure.evaluation.latency_profiler.time.perf_counter")
    def test_single_token_has_ttft_and_no_tpot(self, mock_clock) -> None:
        mock_clock.side_effect = [5.000, 5.080]
        streamer = GenerationLatencyStreamer(device=torch.device("cpu"))
        streamer.start()
        streamer.put(torch.tensor([[1]]))  # prompt
        streamer.put(torch.tensor([[2]]))  # only 1 generated token
        streamer.end()

        self.assertAlmostEqual(streamer.ttft_ms or 0.0, 80.0, places=3)
        self.assertIsNone(streamer.tpot_ms)

    def test_no_generated_tokens_returns_none(self) -> None:
        streamer = GenerationLatencyStreamer(device=torch.device("cpu"))
        streamer.start()
        streamer.end()
        self.assertIsNone(streamer.ttft_ms)
        self.assertIsNone(streamer.tpot_ms)


class TestEvaluatorRealTTFTIntegration(unittest.TestCase):
    """Verify evaluators report real distinct TTFT/TPOT and None when unmeasured."""

    @staticmethod
    def _build_mocks(emit_tokens: bool):
        mock_model = MagicMock()
        mock_param = MagicMock()
        mock_param.device = torch.device("cpu")
        mock_model.parameters.return_value = iter([mock_param])

        def fake_generate(**kwargs):
            streamer = kwargs.get("streamer")
            if emit_tokens and streamer is not None:
                streamer.put(torch.tensor([[1, 2]]))  # prompt
                streamer.put(torch.tensor([[3]]))  # token 1
                streamer.put(torch.tensor([[4]]))  # token 2
                streamer.put(torch.tensor([[5]]))  # token 3
                streamer.end()
            return torch.tensor([[1, 2, 3, 4, 5]])

        mock_model.generate.side_effect = fake_generate

        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 0
        mock_tokenizer.chat_template = None
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }
        mock_tokenizer.batch_decode.return_value = ["#### 42"]
        return mock_model, mock_tokenizer

    def test_all_evaluators_report_real_ttft_and_tpot(self) -> None:
        samples = [("What is 6*7?", "#### 42")]
        extractor = _SingleSampleExtractor(samples)
        config = EvaluationConfig(
            task_type=TaskType.TEXT_GENERATION,
            max_eval_samples=1,
            batch_size=1,
        )

        for evaluator in (
            DeterministicEvaluator(sample_extractor=extractor),
            FinancialEvaluator(sample_extractor=extractor),
            MathEvaluator(sample_extractor=extractor),
        ):
            now = [100.0]
            mock_model = MagicMock()
            mock_param = MagicMock()
            mock_param.device = torch.device("cpu")
            mock_model.parameters.return_value = iter([mock_param])

            def fake_generate(current_now=now, **kwargs):
                streamer = kwargs.get("streamer")
                if streamer is not None:
                    streamer.put(torch.tensor([[1, 2]]))  # prompt
                    current_now[0] += 0.200  # 200ms prefill -> TTFT
                    streamer.put(torch.tensor([[3]]))
                    current_now[0] += 0.020  # 20ms decode step -> TPOT
                    streamer.put(torch.tensor([[4]]))
                    current_now[0] += 0.020  # 20ms decode step -> TPOT
                    streamer.put(torch.tensor([[5]]))
                    streamer.end()
                return torch.tensor([[1, 2, 3, 4, 5]])

            mock_model.generate.side_effect = fake_generate
            mock_tokenizer = MagicMock()
            mock_tokenizer.pad_token_id = 0
            mock_tokenizer.eos_token_id = 0
            mock_tokenizer.chat_template = None
            mock_tokenizer.return_value = {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }
            mock_tokenizer.batch_decode.return_value = ["#### 42"]

            with patch(
                "src.infrastructure.evaluation.latency_profiler.time.perf_counter",
                side_effect=lambda current_now=now: current_now[0],
            ):
                result = evaluator.evaluate(
                    model=mock_model,
                    tokenizer=mock_tokenizer,
                    eval_dataset=samples,
                    eval_config=config,
                    experiment_name="ttft_test",
                    model_id="test_model",
                )
            self.assertAlmostEqual(result.ttft_ms_p50 or 0.0, 200.0, places=1)
            self.assertAlmostEqual(result.tpot_ms_p50 or 0.0, 20.0, places=1)

    def test_mock_without_streamer_callbacks_reports_none(self) -> None:
        samples = [("What is 6*7?", "#### 42")]
        extractor = _SingleSampleExtractor(samples)
        config = EvaluationConfig(
            task_type=TaskType.TEXT_GENERATION,
            max_eval_samples=1,
            batch_size=1,
        )
        model, tokenizer = self._build_mocks(emit_tokens=False)
        result = MathEvaluator(sample_extractor=extractor).evaluate(
            model=model,
            tokenizer=tokenizer,
            eval_dataset=samples,
            eval_config=config,
            experiment_name="ttft_none_test",
            model_id="test_model",
        )
        self.assertIsNone(result.ttft_ms_p50)
        self.assertIsNone(result.ttft_ms_p95)
        self.assertIsNone(result.tpot_ms_p50)
        self.assertIsNone(result.tpot_ms_p95)


if __name__ == "__main__":
    unittest.main()
