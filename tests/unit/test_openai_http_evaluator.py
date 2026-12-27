"""
tests/unit/test_openai_http_evaluator.py
Unit tests for OpenAI-compatible HTTP evaluation adapter, CLI flags, and handler wiring.
"""

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.domain.exceptions import ModelEvaluationError
from src.domain.schemas.config_schema import (
    ArtifactConfig,
    DatasetConfig,
    DatasetSourceType,
    ExperimentConfig,
    ExperimentInfo,
    LLMModelConfig,
    PEFTConfig,
    QuantizationConfig,
    RegistryConfig,
    TrainingArgs,
)
from src.domain.schemas.evaluation_schema import EvaluationConfig
from src.infrastructure.evaluation.openai_http_evaluator import (
    OpenAIHttpEvaluator,
    normalize_openai_base_url,
)
from src.infrastructure.tracking.filesystem_run_tracker import FileSystemRunTracker
from src.presentation.cli import parse_args
from src.presentation.handlers import handle_endpoint_eval_action


class _FakeSSEResponse(io.BytesIO):
    """Minimal file-like HTTP response supporting context manager iteration."""

    def __enter__(self) -> "_FakeSSEResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _make_sse_body(chunks: list[str], include_done: bool = True) -> bytes:
    lines = []
    for text in chunks:
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }
        lines.append(f"data: {json.dumps(payload)}\n\n")
    if include_done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


class TestOpenAIHttpEvaluator(unittest.TestCase):
    def test_normalize_openai_base_url(self) -> None:
        self.assertEqual(normalize_openai_base_url("http://localhost:8000"), "http://localhost:8000/v1")
        self.assertEqual(normalize_openai_base_url("http://localhost:8000/"), "http://localhost:8000/v1")
        self.assertEqual(normalize_openai_base_url("http://localhost:8000/v1"), "http://localhost:8000/v1")
        self.assertEqual(normalize_openai_base_url("http://localhost:8000/v1/"), "http://localhost:8000/v1")
        self.assertEqual(
            normalize_openai_base_url("http://localhost:8000/v1/chat/completions"),
            "http://localhost:8000/v1",
        )
        with self.assertRaises(ModelEvaluationError):
            normalize_openai_base_url("ftp://invalid-host")

    @patch("urllib.request.urlopen")
    def test_evaluate_streams_and_scores_samples(self, mock_urlopen: MagicMock) -> None:
        models_response = _FakeSSEResponse(json.dumps({"data": [{"id": "served-qwen-squad"}]}).encode("utf-8"))
        sample_1_sse = _FakeSSEResponse(_make_sse_body(["Denver", " Broncos"]))
        sample_2_sse = _FakeSSEResponse(_make_sse_body(["Carolina", " Panthers"]))
        mock_urlopen.side_effect = [models_response, sample_1_sse, sample_2_sse]

        evaluator = OpenAIHttpEvaluator(base_url="http://localhost:8000", api_key="secret-token")
        dataset = [
            {
                "context": "Super Bowl 50 featured the Denver Broncos and Carolina Panthers.",
                "question": "Which AFC team played?",
                "answers": {"text": ["Denver Broncos"]},
            },
            {
                "context": "Super Bowl 50 featured the Denver Broncos and Carolina Panthers.",
                "question": "Which NFC team played?",
                "answers": {"text": ["Carolina Panthers"]},
            },
        ]
        eval_config = EvaluationConfig(
            evaluator_type="deterministic",
            eval_split="validation",
            max_eval_samples=2,
            max_new_tokens=32,
            temperature=0.0,
            min_f1_threshold=0.7,
        )

        result = evaluator.evaluate(
            model=None,
            tokenizer=None,
            eval_dataset=dataset,
            eval_config=eval_config,
            experiment_name="squad_http_test",
            model_id="fallback-model",
        )

        self.assertEqual(result.model_id, "served-qwen-squad")
        self.assertEqual(result.total_samples, 2)
        self.assertEqual(result.metrics.exact_match, 1.0)
        self.assertEqual(result.metrics.f1_score, 1.0)
        self.assertEqual(result.metrics.rouge_l, 1.0)
        self.assertTrue(result.passed_quality_gate)
        self.assertIsNotNone(result.ttft_ms_p50)
        self.assertIsNotNone(result.tpot_ms_p50)
        self.assertIsNone(result.peak_memory_mb)

        # Verify Authorization header sent on POST
        post_req = mock_urlopen.call_args_list[1].args[0]
        self.assertEqual(post_req.get_header("Authorization"), "Bearer secret-token")
        self.assertEqual(post_req.full_url, "http://localhost:8000/v1/chat/completions")

    @patch("urllib.request.urlopen")
    def test_evaluate_raises_domain_error_on_http_failure(self, mock_urlopen: MagicMock) -> None:
        http_err = urllib.error.HTTPError(
            url="http://localhost:8000/v1/chat/completions",
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"engine overloaded"),
        )
        mock_urlopen.side_effect = http_err

        evaluator = OpenAIHttpEvaluator(base_url="http://localhost:8000/v1", model_name="my-model")
        dataset = [{"question": "Q?", "answer": "A"}]
        eval_config = EvaluationConfig(evaluator_type="deterministic", max_eval_samples=1)

        with self.assertRaises(ModelEvaluationError) as ctx:
            evaluator.evaluate(
                model=None,
                tokenizer=None,
                eval_dataset=dataset,
                eval_config=eval_config,
                experiment_name="http_err_test",
                model_id="my-model",
            )
        self.assertIn("HTTP 503", str(ctx.exception))

    def test_cli_parses_eval_endpoint_flags(self) -> None:
        args = parse_args(
            [
                "--eval-only",
                "--eval-endpoint",
                "http://localhost:8000/v1",
                "--eval-model",
                "qwen-squad",
                "--eval-timeout",
                "45",
            ]
        )
        self.assertTrue(args.eval_only)
        self.assertEqual(args.eval_endpoint, "http://localhost:8000/v1")
        self.assertEqual(args.eval_model, "qwen-squad")
        self.assertEqual(args.eval_timeout, 45.0)

    @patch("urllib.request.urlopen")
    @patch("src.presentation.handlers.build_endpoint_eval_usecase")
    def test_handle_endpoint_eval_action_end_to_end(
        self,
        mock_build: MagicMock,
        mock_urlopen: MagicMock,
    ) -> None:
        mock_urlopen.return_value = _FakeSSEResponse(_make_sse_body(["42"]))

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "exp_http_eval"
            config = ExperimentConfig(
                experiment=ExperimentInfo(name="exp_http_eval"),
                dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="openai/gsm8k"),
                llm_model=LLMModelConfig(llm_model_id="Qwen/Qwen2.5-3B-Instruct"),
                quantization=QuantizationConfig(),
                peft=PEFTConfig(),
                training_args=TrainingArgs(fp16=False, bf16=False),
                evaluation=EvaluationConfig(
                    evaluator_type="deterministic",
                    eval_split="validation",
                    max_eval_samples=1,
                    compare_with_base_model=True,
                    min_f1_threshold=0.7,
                ),
                registry=RegistryConfig(model_name="test/model"),
                artifact=ArtifactConfig(output_dir=str(output_dir)),
            )

            from src.application.usecases.evaluate_model_usecase import EvaluateModelUseCase

            evaluator = OpenAIHttpEvaluator(base_url="http://localhost:8000/v1", model_name="qwen-squad")
            eval_usecase = EvaluateModelUseCase(evaluator=evaluator)
            mock_loader = MagicMock()
            mock_loader.load_data.return_value = [{"question": "What is 6*7?", "answer": "42"}]
            mock_factory = MagicMock()
            mock_factory.get_loader.return_value = mock_loader
            tracker = FileSystemRunTracker(base_outputs_dir=Path(tmp_dir))

            mock_build.return_value = (eval_usecase, mock_factory, tracker)

            args = parse_args(["--eval-only", "--eval-endpoint", "http://localhost:8000/v1"])
            presenter = MagicMock()
            rc = handle_endpoint_eval_action(args, config=config, presenter=presenter)

            self.assertEqual(rc, 0)
            presenter.render_pipeline_summary.assert_called_once()
            result = presenter.render_pipeline_summary.call_args.args[0]
            self.assertEqual(result.status, "SUCCESS")
            self.assertEqual(result.evaluation.metrics.exact_match, 1.0)
            self.assertTrue((Path(result.output_dir) / "evaluation_report.json").exists())
            self.assertTrue((Path(result.output_dir) / "evaluation_report.md").exists())
            self.assertTrue((Path(result.output_dir) / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
