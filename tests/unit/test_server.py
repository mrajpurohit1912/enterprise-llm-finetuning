"""
tests/unit/test_server.py
Unit tests verifying the FastAPI OpenAI-compatible inference server.
"""

import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("fastapi", reason="serving extra (fastapi) not installed")
pytest.importorskip(
    "prometheus_fastapi_instrumentator",
    reason="serving extra (prometheus-fastapi-instrumentator) not installed",
)

from fastapi.testclient import TestClient

from src.domain.exceptions import ModelInferenceError
from src.domain.schemas.inference_schema import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    UsageInfo,
)
from src.presentation.server import create_app


class TestInferenceServer(unittest.TestCase):
    """Unit tests for FastAPI inference server routes and error handling."""

    @patch("src.presentation.server.InferenceEngineFactory.get_engine")
    def setUp(self, mock_get_engine: MagicMock) -> None:
        self.mock_engine = MagicMock()
        self.mock_engine.engine_name = "mock_vllm"
        mock_get_engine.return_value = self.mock_engine

        # Create FastAPI application
        self.app = create_app(
            model_path="mock/llama-3.2-3b",
            engine_type="vllm",
            quantization="bitsandbytes",
            max_model_len=2048,
        )

        # Use TestClient with lifespan context
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)

    def test_health_check_endpoint(self) -> None:
        """GET /health returns healthy status and configured model."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["model"], "mock/llama-3.2-3b")

    def test_metrics_endpoint(self) -> None:
        """GET /metrics returns Prometheus scraped metrics."""
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertIn("python_gc_objects_collected_total", response.text)

    def test_list_models_endpoint(self) -> None:
        """GET /v1/models returns OpenAI-compliant model list."""
        response = self.client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["object"], "list")
        self.assertEqual(len(data["data"]), 1)
        self.assertEqual(data["data"][0]["id"], "mock/llama-3.2-3b")
        self.assertEqual(data["data"][0]["object"], "model")

    def test_chat_completions_unary(self) -> None:
        """POST /v1/chat/completions (stream=False) returns full OpenAI JSON response."""
        expected_response = ChatCompletionResponse(
            id="chatcmpl-server-001",
            created=1234567890,
            model="mock/llama-3.2-3b",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="Financial answer"),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=10, total_tokens=15),
        )

        self.app.state.generate_usecase.execute = AsyncMock(return_value=expected_response)

        payload = {
            "model": "mock/llama-3.2-3b",
            "messages": [{"role": "user", "content": "What is net income?"}],
            "stream": False,
        }

        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["id"], "chatcmpl-server-001")
        self.assertEqual(data["choices"][0]["message"]["content"], "Financial answer")
        self.assertEqual(data["usage"]["total_tokens"], 15)

    def test_chat_completions_streaming(self) -> None:
        """POST /v1/chat/completions (stream=True) returns SSE formatted text stream."""

        async def mock_stream_execute(*args: object, **kwargs: object) -> AsyncIterator[str]:
            yield 'data: {"id": "chunk-1"}\n\n'
            yield 'data: {"id": "chunk-2"}\n\n'
            yield "data: [DONE]\n\n"

        self.app.state.stream_usecase.execute = mock_stream_execute

        payload = {
            "model": "mock/llama-3.2-3b",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }

        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertIn("chunk-1", response.text)
        self.assertIn("chunk-2", response.text)
        self.assertIn("[DONE]", response.text)

    def test_domain_error_handling(self) -> None:
        """Domain exceptions are caught and transformed into OpenAI-compatible HTTP 400."""
        self.app.state.generate_usecase.execute = AsyncMock(
            side_effect=ModelInferenceError("CUDA out of memory during generation")
        )

        payload = {
            "model": "mock/llama-3.2-3b",
            "messages": [{"role": "user", "content": "Trigger failure"}],
            "stream": False,
        }

        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("error", data)
        self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertIn("CUDA out of memory", data["error"]["message"])


if __name__ == "__main__":
    unittest.main()
