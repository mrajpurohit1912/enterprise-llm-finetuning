"""
src/infrastructure/evaluation/latency_profiler.py
Accurate TTFT (Time To First Token) and TPOT (Time Per Output Token) measurement
for Hugging Face model.generate() via a lightweight BaseStreamer.
"""

import time
from typing import Any

import torch
from transformers.generation.streamers import BaseStreamer


class GenerationLatencyStreamer(BaseStreamer):
    """
    Lightweight BaseStreamer recording real prefill TTFT and inter-token decode TPOT.

    Hugging Face GenerationMixin.generate() calls put() once with the input prompt
    before prefill, and then once per generated token step.
    """

    def __init__(self, device: torch.device | None = None) -> None:
        self._device = device
        self._prompt_seen = False
        self.start_time: float | None = None
        self.first_token_time: float | None = None
        self.last_token_time: float | None = None
        self.decode_steps: int = 0

    def _sync_if_cuda(self) -> None:
        if self._device is not None and self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self._device)

    def start(self) -> None:
        """Reset state and capture prefill start timestamp."""
        self._sync_if_cuda()
        self._prompt_seen = False
        self.first_token_time = None
        self.last_token_time = None
        self.decode_steps = 0
        self.start_time = time.perf_counter()

    def put(self, value: Any) -> None:
        """Ignore the initial prompt push, then timestamp each generated token step."""
        if not self._prompt_seen:
            self._prompt_seen = True
            return

        self._sync_if_cuda()
        now = time.perf_counter()
        if self.first_token_time is None:
            self.first_token_time = now
        self.last_token_time = now
        self.decode_steps += 1

    def end(self) -> None:
        """Synchronize GPU kernels when generation finishes."""
        self._sync_if_cuda()

    @property
    def total_duration_s(self) -> float | None:
        """Total elapsed wall-clock duration from start() to the last recorded token."""
        if self.start_time is None:
            return None
        end_ref = self.last_token_time if self.last_token_time is not None else time.perf_counter()
        return max(0.0, end_ref - self.start_time)

    @property
    def ttft_ms(self) -> float | None:
        """
        Real Time To First Token (prefill + first generated token) in milliseconds.
        Returns None if the streamer never received a generated token.
        """
        if self.start_time is None or self.first_token_time is None:
            return None
        return max(0.0, (self.first_token_time - self.start_time) * 1000.0)

    @property
    def tpot_ms(self) -> float | None:
        """
        True inter-token decode latency excluding prefill (TTFT) in milliseconds.
        Requires at least 2 generated token steps so prefill is never conflated with decode.
        """
        if (
            self.first_token_time is None
            or self.last_token_time is None
            or self.decode_steps < 2
        ):
            return None
        return max(
            0.0,
            ((self.last_token_time - self.first_token_time) / (self.decode_steps - 1)) * 1000.0,
        )


__all__ = ["GenerationLatencyStreamer"]
