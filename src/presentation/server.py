"""
src/presentation/server.py
Enterprise FastAPI server exposing OpenAI-compatible endpoints for local LLM serving.
"""

import gc
from contextlib import asynccontextmanager
from typing import Any

import structlog
import torch
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from src.application.usecases.generate_completion_usecase import (
    GenerateCompletionUseCase,
)
from src.application.usecases.stream_completion_usecase import StreamCompletionUseCase
from src.domain.exceptions import DomainError
from src.domain.schemas.inference_schema import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from src.infrastructure.factories.inference_factory import InferenceEngineFactory

logger = structlog.get_logger(__name__)


def create_app(
    model_path: str = "meta-llama/Llama-3.2-3B-Instruct",
    engine_type: str = "transformers",
    quantization: str | None = "4bit",
    max_model_len: int = 1024,
    gpu_memory_utilization: float = 0.90,
    cpu_offload_gb: float = 0.0,
) -> FastAPI:
    """
    Application factory initializing the FastAPI server and dependency lifecycle.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "inference_server_starting",
            model_path=model_path,
            engine_type=engine_type,
            quantization=quantization,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            cpu_offload_gb=cpu_offload_gb,
        )

        # 1. Initialize inference engine via Factory
        engine = InferenceEngineFactory.get_engine(
            engine_type=engine_type,
            model_path=model_path,
            quantization=quantization,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            cpu_offload_gb=cpu_offload_gb,
        )

        # 2. Wire application use cases into app.state
        app.state.engine = engine
        app.state.model_name = model_path
        app.state.generate_usecase = GenerateCompletionUseCase(engine=engine)
        app.state.stream_usecase = StreamCompletionUseCase(engine=engine)

        logger.info("inference_server_ready", engine=engine.engine_name)
        yield

        # 3. Graceful shutdown: Clean up GPU memory
        logger.info("inference_server_shutting_down")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    app = FastAPI(
        title="OpenAI-Compatible LLM Inference Server",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Expose Prometheus /metrics endpoint for scrapers (e.g. Grafana Alloy)
    Instrumentator().instrument(app).expose(app, endpoint="/metrics", tags=["Monitoring"])

    # Enable CORS for local dashboards or frontend apps
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Global Domain Exception Handler -> OpenAI Error Schema
    @app.exception_handler(DomainError)
    async def domain_exception_handler(request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": None,
                    "code": status.HTTP_400_BAD_REQUEST,
                }
            },
        )

    @app.get("/health", tags=["Monitoring"])
    async def health_check() -> dict[str, str]:
        """Health and readiness probe."""
        return {
            "status": "healthy",
            "model": getattr(app.state, "model_name", "uninitialized"),
        }

    @app.get("/v1/models", tags=["OpenAI Compatible"])
    async def list_models() -> dict[str, Any]:
        """Lists currently loaded foundation/fine-tuned model."""
        model_name = getattr(app.state, "model_name", "default")
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "organization",
                }
            ],
        }

    @app.post("/v1/chat/completions", tags=["OpenAI Compatible"])
    async def create_chat_completion(request: ChatCompletionRequest):
        """
        OpenAI-compatible chat completion endpoint supporting both unary JSON and SSE streaming.
        """
        if request.stream:
            stream_generator = app.state.stream_usecase.execute(request)
            return StreamingResponse(
                stream_generator,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        response: ChatCompletionResponse = await app.state.generate_usecase.execute(request)
        return response

    return app
