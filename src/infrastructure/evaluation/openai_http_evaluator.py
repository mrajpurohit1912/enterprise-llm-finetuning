"""
src/infrastructure/evaluation/openai_http_evaluator.py
OpenAI-compatible HTTP evaluation adapter for scoring live serving endpoints (e.g. vLLM).
"""

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from src.domain.exceptions import ModelEvaluationError
from src.domain.interfaces.evaluator import EvaluatorBase
from src.domain.interfaces.sample_extractor import ISampleExtractor
from src.domain.schemas.evaluation_schema import (
    EvaluationConfig,
    EvaluationResult,
    EvaluationSample,
    MetricScores,
)
from src.infrastructure.evaluation.answer_extractor import AnswerExtractor
from src.infrastructure.evaluation.deterministic_evaluator import DeterministicEvaluator
from src.infrastructure.evaluation.sample_extractor import EvaluationSampleExtractor

logger = logging.getLogger(__name__)


def normalize_openai_base_url(endpoint_url: str) -> str:
    """
    Normalize an OpenAI-compatible endpoint URL to its ``/v1`` base URL.

    Accepts ``http://host:port``, ``http://host:port/v1``, or a full
    ``http://host:port/v1/chat/completions`` URL.
    """
    raw = endpoint_url.strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ModelEvaluationError(
            f"Invalid --eval-endpoint URL '{endpoint_url}'. Expected an http(s) URL such as 'http://localhost:8000/v1'."
        )

    if raw.endswith("/chat/completions"):
        raw = raw[: -len("/chat/completions")].rstrip("/")
    if not raw.endswith("/v1"):
        raw = f"{raw}/v1"
    return raw


class OpenAIHttpEvaluator(EvaluatorBase):
    """
    Evaluates a live OpenAI-compatible HTTP server (such as vLLM via ``--serve``)
    over ``/v1/chat/completions`` using Server-Sent Events (SSE) streaming to capture
    real TTFT and TPOT telemetry without loading a local PyTorch model.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        sample_extractor: ISampleExtractor | None = None,
    ) -> None:
        self.base_url = normalize_openai_base_url(base_url)
        self.model_name = model_name.strip() if model_name and model_name.strip() else None
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._sample_extractor = sample_extractor or EvaluationSampleExtractor()

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _resolve_model_name(self, fallback_model_id: str) -> str:
        """Use explicit model override, otherwise query ``GET /v1/models`` and fall back cleanly."""
        if self.model_name:
            return self.model_name

        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, headers={"Accept": "application/json", **self._auth_header()}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout_seconds, 15.0)) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            data = payload.get("data")
            if isinstance(data, list) and data and isinstance(data[0], dict):
                detected = data[0].get("id")
                if isinstance(detected, str) and detected.strip():
                    logger.info("Auto-detected served model '%s' from %s", detected, url)
                    return detected.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not auto-detect served model from %s (%s). Falling back to '%s'.",
                url,
                exc,
                fallback_model_id,
            )
        return fallback_model_id

    def _auth_header(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def _stream_chat_completion(
        self,
        prompt: str,
        model_name: str,
        eval_config: EvaluationConfig,
    ) -> tuple[str, float | None, float | None, int]:
        """
        Send a streaming chat completion request and return:
        ``(prediction_text, ttft_ms, tpot_ms, chunk_token_count)``.
        """
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": eval_config.temperature,
            "max_tokens": eval_config.max_new_tokens,
            "stream": True,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=self._build_headers(),
            method="POST",
        )

        start_time = time.perf_counter()
        first_token_time: float | None = None
        last_token_time: float | None = None
        content_parts: list[str] = []
        non_empty_chunks = 0

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue

                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        logger.debug("Skipping malformed SSE chunk from %s", url)
                        continue

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        now = time.perf_counter()
                        if first_token_time is None:
                            first_token_time = now
                        last_token_time = now
                        non_empty_chunks += 1
                        content_parts.append(text)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise ModelEvaluationError(
                f"Evaluation endpoint '{url}' returned HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ModelEvaluationError(f"Failed to reach evaluation endpoint '{url}': {exc.reason}") from exc
        except TimeoutError as exc:
            raise ModelEvaluationError(
                f"Request to evaluation endpoint '{url}' timed out after {self.timeout_seconds}s."
            ) from exc

        ttft_ms = (first_token_time - start_time) * 1000.0 if first_token_time is not None else None
        tpot_ms = (
            ((last_token_time - first_token_time) * 1000.0) / (non_empty_chunks - 1)
            if first_token_time is not None and last_token_time is not None and non_empty_chunks > 1
            else None
        )
        return "".join(content_parts), ttft_ms, tpot_ms, non_empty_chunks

    def evaluate(
        self,
        model: Any,
        tokenizer: Any,
        eval_dataset: Any,
        eval_config: EvaluationConfig,
        experiment_name: str,
        model_id: str,
    ) -> EvaluationResult:
        """
        Evaluate a live OpenAI-compatible HTTP endpoint against ``eval_dataset``.
        ``model`` and ``tokenizer`` are unused because inference runs on the remote server.
        """
        served_model = self._resolve_model_name(model_id)
        logger.info(
            "Starting HTTP endpoint evaluation against '%s' (model: '%s')...",
            self.base_url,
            served_model,
        )

        samples = self._sample_extractor.extract_samples(eval_dataset, eval_config=eval_config)
        if not samples:
            logger.warning("No evaluation samples found. Returning empty evaluation result.")
            return EvaluationResult(
                experiment_name=experiment_name,
                model_id=served_model,
                task_type=eval_config.task_type,
                eval_split=eval_config.eval_split,
                total_samples=0,
                metrics=MetricScores(exact_match=0.0, f1_score=0.0, rouge_l=0.0),
                latency_per_sample_ms=0.0,
                throughput_tokens_per_sec=0.0,
                passed_quality_gate=True,
                sample_details=[],
            )

        evaluated_samples: list[EvaluationSample] = []
        exact_matches: list[float] = []
        f1_scores: list[float] = []
        rouge_l_scores: list[float] = []
        ttft_measurements_ms: list[float] = []
        tpot_measurements_ms: list[float] = []
        total_generated_tokens = 0

        eval_start_time = time.perf_counter()

        for raw_prompt, raw_truth in samples:
            prediction_raw, ttft_ms, tpot_ms, chunk_count = self._stream_chat_completion(
                prompt=raw_prompt,
                model_name=served_model,
                eval_config=eval_config,
            )
            prediction = prediction_raw.strip()
            ground_truth = raw_truth.strip()
            total_generated_tokens += chunk_count

            if ttft_ms is not None:
                ttft_measurements_ms.append(ttft_ms)
            if tpot_ms is not None:
                tpot_measurements_ms.append(tpot_ms)

            extracted_pred = AnswerExtractor.extract_answer(
                prediction,
                strategy=eval_config.answer_format,
                custom_regex=eval_config.answer_regex,
            )
            extracted_truth = AnswerExtractor.extract_answer(
                ground_truth,
                strategy=eval_config.answer_format,
                custom_regex=eval_config.answer_regex,
            )

            em = DeterministicEvaluator.compute_exact_match(extracted_pred, extracted_truth)
            f1 = DeterministicEvaluator.compute_token_f1(extracted_pred, extracted_truth)
            rouge_l = DeterministicEvaluator.compute_rouge_l(extracted_pred, extracted_truth)

            exact_matches.append(em)
            f1_scores.append(f1)
            rouge_l_scores.append(rouge_l)

            evaluated_samples.append(
                EvaluationSample(
                    prompt=raw_prompt,
                    ground_truth=ground_truth,
                    prediction=prediction,
                    extracted_ground_truth=extracted_truth,
                    extracted_prediction=extracted_pred,
                    exact_match=bool(em == 1.0),
                    f1_score=round(f1, 4),
                )
            )

        total_eval_time = time.perf_counter() - eval_start_time
        total_eval_samples = len(evaluated_samples)

        mean_em = sum(exact_matches) / total_eval_samples if total_eval_samples > 0 else 0.0
        mean_f1 = sum(f1_scores) / total_eval_samples if total_eval_samples > 0 else 0.0
        mean_rouge_l = sum(rouge_l_scores) / total_eval_samples if total_eval_samples > 0 else 0.0

        avg_latency_ms = (total_eval_time / total_eval_samples) * 1000.0 if total_eval_samples > 0 else 0.0
        throughput = total_generated_tokens / total_eval_time if total_eval_time > 0 else 0.0

        def calc_percentile(arr: list[float], p: float) -> float | None:
            if not arr:
                return None
            sorted_arr = sorted(arr)
            idx = int(len(sorted_arr) * p)
            return round(sorted_arr[min(idx, len(sorted_arr) - 1)], 2)

        passed_gate = True
        if eval_config.min_f1_threshold is not None:
            passed_gate = mean_f1 >= eval_config.min_f1_threshold
        if eval_config.min_exact_match_threshold is not None:
            passed_gate = passed_gate and (mean_em >= eval_config.min_exact_match_threshold)

        logger.info(
            "HTTP evaluation complete: EM=%.4f, F1=%.4f, ROUGE-L=%.4f, Throughput=%.2f tok/s (Passed Gate: %s)",
            mean_em,
            mean_f1,
            mean_rouge_l,
            throughput,
            passed_gate,
        )

        return EvaluationResult(
            experiment_name=experiment_name,
            model_id=served_model,
            task_type=eval_config.task_type,
            eval_split=eval_config.eval_split,
            total_samples=total_eval_samples,
            metrics=MetricScores(
                exact_match=round(mean_em, 4),
                f1_score=round(mean_f1, 4),
                rouge_l=round(mean_rouge_l, 4),
            ),
            latency_per_sample_ms=round(avg_latency_ms, 2),
            throughput_tokens_per_sec=round(throughput, 2),
            ttft_ms_p50=calc_percentile(ttft_measurements_ms, 0.50),
            ttft_ms_p95=calc_percentile(ttft_measurements_ms, 0.95),
            tpot_ms_p50=calc_percentile(tpot_measurements_ms, 0.50),
            tpot_ms_p95=calc_percentile(tpot_measurements_ms, 0.95),
            peak_memory_mb=None,
            passed_quality_gate=passed_gate,
            sample_details=evaluated_samples,
        )
