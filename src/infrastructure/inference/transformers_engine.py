"""
src/infrastructure/inference/transformers_engine.py
Hugging Face Transformers inference engine adapter with dynamic 4-bit quantization support.
"""

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import structlog
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from src.domain.exceptions import ModelInferenceError
from src.domain.interfaces.inference_engine import IInferenceEngine
from src.domain.schemas.inference_schema import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    UsageInfo,
)

logger = structlog.get_logger(__name__)


class TransformersInferenceEngine(IInferenceEngine):
    """
    Inference adapter using Hugging Face Transformers with dynamic BitsAndBytes quantization.
    Loads 16-bit foundation/fine-tuned models directly into 4-bit NF4 GPU VRAM (~1.9GB).
    """

    def __init__(
        self,
        model_path: str,
        quantization: str | None = "4bit",
        max_model_len: int = 1024,
        **kwargs: Any,
    ) -> None:
        self.model_path = model_path
        self.max_model_len = max_model_len

        logger.info(
            "transformers_engine_initializing",
            model_path=model_path,
            quantization=quantization,
        )

        quantization_config = None
        if quantization == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif quantization == "8bit":
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.float16 if quantization is None else None,
            trust_remote_code=False,
        )
        self._model.eval()

        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        logger.info(
            "transformers_engine_ready",
            device=str(self._model.device),
            vram_gb=round(torch.cuda.memory_allocated() / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0,
        )

    @property
    def engine_name(self) -> str:
        return "transformers"

    def _convert_messages_to_prompt(self, messages: list[ChatMessage]) -> str:
        formatted = [{"role": m.role, "content": m.content} for m in messages]
        return self._tokenizer.apply_chat_template(
            formatted,
            tokenize=False,
            add_generation_prompt=True,
        )

    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Execute non-streaming generation on a worker thread to keep FastAPI responsive."""

        def _sync_generate() -> ChatCompletionResponse:
            prompt = self._convert_messages_to_prompt(request.messages)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            prompt_tokens = inputs.input_ids.shape[1]

            gen_kwargs = {
                "input_ids": inputs.input_ids,
                "attention_mask": inputs.attention_mask,
                "max_new_tokens": request.max_tokens,
                "temperature": request.temperature if request.temperature > 0 else None,
                "top_p": request.top_p if request.temperature > 0 else None,
                "do_sample": request.temperature > 0,
                "pad_token_id": self._tokenizer.eos_token_id,
            }

            try:
                with torch.no_grad():
                    output_ids = self._model.generate(**gen_kwargs)
            except Exception as e:
                raise ModelInferenceError(f"Transformers generation failed: {e}") from e

            new_tokens = output_ids[0][prompt_tokens:]
            completion_tokens = len(new_tokens)
            generated_text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

            return ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                created=int(time.time()),
                model=request.model,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=generated_text),
                        finish_reason="stop",
                    )
                ],
                usage=UsageInfo(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
            )

        return await asyncio.to_thread(_sync_generate)

    async def stream_generate(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Stream generated token chunks in real-time using TextIteratorStreamer."""
        prompt = self._convert_messages_to_prompt(request.messages)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        gen_kwargs = {
            "input_ids": inputs.input_ids,
            "attention_mask": inputs.attention_mask,
            "max_new_tokens": request.max_tokens,
            "temperature": request.temperature if request.temperature > 0 else None,
            "top_p": request.top_p if request.temperature > 0 else None,
            "do_sample": request.temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
            "streamer": streamer,
        }

        # Run model.generate in a background daemon thread
        thread = threading.Thread(target=self._model.generate, kwargs=gen_kwargs)
        thread.start()

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()

        while True:
            # Non-blocking fetch of next token from streamer
            token_text = await loop.run_in_executor(None, next, streamer, None)
            if token_text is None:
                break

            yield ChatCompletionChunk(
                id=request_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=ChatCompletionChunkDelta(content=token_text),
                        finish_reason=None,
                    )
                ],
            )

        # Final terminal chunk with finish_reason="stop"
        yield ChatCompletionChunk(
            id=request_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionChunkDelta(content=""),
                    finish_reason="stop",
                )
            ],
        )

        thread.join()


__all__ = ["TransformersInferenceEngine"]
