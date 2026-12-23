"""
src/infrastructure/evaluation/math_evaluator.py
Quantitative math & reasoning evaluation adapter implementing EvaluatorBase.
Extracts final answers dynamically (e.g. GSM8K '####', LaTeX '\\boxed{}', markers)
and scores exact numerical equivalence without misleading 100x percentage scaling.
"""

import collections
import logging
import statistics
import string
import time
from typing import Any

import torch
from tqdm import tqdm

from src.domain.interfaces.evaluator import EvaluatorBase
from src.domain.interfaces.sample_extractor import ISampleExtractor
from src.domain.schemas.evaluation_schema import (
    EvaluationConfig,
    EvaluationResult,
    EvaluationSample,
    MetricScores,
)
from src.infrastructure.evaluation.answer_extractor import AnswerExtractor
from src.infrastructure.evaluation.latency_profiler import GenerationLatencyStreamer
from src.infrastructure.evaluation.numerical_parser import FinancialNumericalParser
from src.infrastructure.evaluation.sample_extractor import EvaluationSampleExtractor

logger = logging.getLogger(__name__)


class MathEvaluator(EvaluatorBase):
    """
    Evaluator specialized for math and numerical reasoning benchmarks
    (GSM8K, MATH, SVAMP, ASDiv, AQuA, arithmetic QA).
    """

    def __init__(
        self,
        sample_extractor: ISampleExtractor | None = None,
        parser: FinancialNumericalParser | None = None,
    ) -> None:
        self._sample_extractor = sample_extractor or EvaluationSampleExtractor()
        self._parser = parser or FinancialNumericalParser()

    def evaluate(
        self,
        model: Any,
        tokenizer: Any,
        eval_dataset: Any,
        eval_config: EvaluationConfig,
        experiment_name: str,
        model_id: str,
    ) -> EvaluationResult:
        """Execute batched math evaluation focusing on final extracted numerical answers."""
        logger.info("Starting math evaluation for model '%s'...", model_id)

        samples = self._sample_extractor.extract_samples(eval_dataset, eval_config=eval_config)
        if not samples:
            logger.warning("No evaluation samples found. Returning empty evaluation result.")
            return EvaluationResult(
                experiment_name=experiment_name,
                model_id=model_id,
                task_type=eval_config.task_type,
                eval_split=eval_config.eval_split,
                total_samples=0,
                metrics=MetricScores(
                    exact_match=0.0,
                    numeric_exact_match=0.0,
                    f1_score=0.0,
                    rouge_l=0.0,
                    tolerance_accuracy_5pct=0.0,
                    tolerance_accuracy_1pct=0.0,
                    sign_accuracy=0.0,
                    parseable_number_rate=0.0,
                ),
                latency_per_sample_ms=0.0,
                throughput_tokens_per_sec=0.0,
                passed_quality_gate=True,
                sample_details=[],
            )

        model.eval()
        device = next(model.parameters()).device

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        orig_padding_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id or 0

        batch_size = max(1, eval_config.batch_size)
        answer_format = eval_config.answer_format
        answer_regex = eval_config.answer_regex
        # For math, disable 100x ratio/percent alignment unless explicitly opted in
        allow_scale_alignment = (
            eval_config.allow_percentage_scale_alignment
            if eval_config.allow_percentage_scale_alignment is not None
            else False
        )
        target_tol = (
            eval_config.numerical_tolerance if eval_config.numerical_tolerance is not None else 0.05
        )

        total_generated_tokens = 0
        evaluated_samples: list[EvaluationSample] = []

        exact_matches: list[float] = []
        numeric_exact_matches: list[float] = []
        f1_scores: list[float] = []
        rouge_l_scores: list[float] = []

        parseable_count = 0
        within_5pct_count = 0
        within_1pct_count = 0
        within_custom_tol_count = 0
        sign_match_count = 0
        relative_errors: list[float] = []

        bucket_exact = 0
        bucket_under_1pct = 0
        bucket_1_to_5pct = 0
        bucket_5_to_20pct = 0
        bucket_over_20pct = 0
        bucket_unparseable = 0

        sample_latencies_ms: list[float] = []
        tpot_measurements_ms: list[float] = []
        ttft_measurements_ms: list[float] = []

        eval_start_time = time.perf_counter()

        try:
            with tqdm(
                total=len(samples),
                desc=f"Evaluating {model_id.split('/')[-1]}",
                unit="sample",
            ) as pbar:
                for i in range(0, len(samples), batch_size):
                    batch = samples[i : i + batch_size]
                    batch_prompts = [self._format_prompt(p, tokenizer) for p, _ in batch]
                    batch_truths = [gt for _, gt in batch]

                    encoded = tokenizer(
                        batch_prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1536,
                    )
                    inputs = {k: v.to(device) for k, v in encoded.items()}
                    input_length = inputs["input_ids"].shape[1]

                    latency_streamer = GenerationLatencyStreamer(device=device)
                    latency_streamer.start()
                    with torch.inference_mode():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=eval_config.max_new_tokens,
                            temperature=eval_config.temperature,
                            do_sample=eval_config.temperature > 0.0,
                            pad_token_id=tokenizer.pad_token_id,
                            streamer=latency_streamer,
                        )
                    latency_streamer.end()
                    batch_duration = time.perf_counter() - (latency_streamer.start_time or time.perf_counter())

                    newly_generated_tokens = outputs[:, input_length:]
                    decoded_predictions = tokenizer.batch_decode(
                        newly_generated_tokens, skip_special_tokens=True
                    )

                    batch_new_tokens_count = newly_generated_tokens.numel()
                    total_generated_tokens += batch_new_tokens_count

                    avg_sample_ms = (batch_duration / len(batch)) * 1000.0
                    sample_latencies_ms.extend([avg_sample_ms] * len(batch))

                    if latency_streamer.ttft_ms is not None:
                        ttft_measurements_ms.append(latency_streamer.ttft_ms)
                    if latency_streamer.tpot_ms is not None:
                        tpot_measurements_ms.append(latency_streamer.tpot_ms)

                    del encoded, inputs, outputs, newly_generated_tokens

                    for idx, prediction_str in enumerate(decoded_predictions):
                        prediction = prediction_str.strip()
                        ground_truth = batch_truths[idx].strip()
                        raw_prompt = batch[idx][0]

                        extracted_pred = AnswerExtractor.extract_answer(
                            prediction,
                            strategy=answer_format,
                            custom_regex=answer_regex,
                        )
                        extracted_truth = AnswerExtractor.extract_answer(
                            ground_truth,
                            strategy=answer_format,
                            custom_regex=answer_regex,
                        )

                        pred_num = self._parser.parse_float(
                            extracted_pred,
                            answer_format="raw",
                        )
                        truth_num = self._parser.parse_float(
                            extracted_truth,
                            answer_format="raw",
                        )

                        if pred_num is not None:
                            parseable_count += 1

                        rel_err: float | None = None
                        within_tol: bool | None = None
                        is_num_exact = False

                        if pred_num is not None and truth_num is not None:
                            is_num_exact = self._parser.is_exact_numeric_match(pred_num, truth_num)
                            rel_err = self._parser.compute_relative_error(
                                pred_num,
                                truth_num,
                                allow_scale_alignment=allow_scale_alignment,
                            )
                            relative_errors.append(rel_err)

                            if rel_err <= 0.05:
                                within_5pct_count += 1
                            if rel_err <= 0.01:
                                within_1pct_count += 1
                            within_tol = rel_err <= target_tol
                            if within_tol:
                                within_custom_tol_count += 1

                            if self._parser.is_sign_match(pred_num, truth_num):
                                sign_match_count += 1

                            if is_num_exact:
                                bucket_exact += 1
                            elif rel_err <= 0.01:
                                bucket_under_1pct += 1
                            elif rel_err <= 0.05:
                                bucket_1_to_5pct += 1
                            elif rel_err <= 0.20:
                                bucket_5_to_20pct += 1
                            else:
                                bucket_over_20pct += 1
                        else:
                            bucket_unparseable += 1

                        # For math, EM checks exact numerical equivalence when both parse,
                        # falling back to normalized final-answer string match otherwise.
                        str_em = self.compute_exact_match(extracted_pred, extracted_truth)
                        em = 1.0 if (is_num_exact or (pred_num is None and str_em == 1.0)) else 0.0
                        f1 = self.compute_token_f1(extracted_pred, extracted_truth)
                        rouge_l = self.compute_rouge_l(extracted_pred, extracted_truth)

                        exact_matches.append(em)
                        numeric_exact_matches.append(1.0 if is_num_exact else 0.0)
                        f1_scores.append(f1)
                        rouge_l_scores.append(rouge_l)

                        evaluated_samples.append(
                            EvaluationSample(
                                prompt=raw_prompt,
                                ground_truth=ground_truth,
                                prediction=prediction,
                                extracted_ground_truth=extracted_truth,
                                extracted_prediction=extracted_pred,
                                exact_match=(em == 1.0),
                                f1_score=round(f1, 4),
                                parsed_ground_truth=truth_num,
                                parsed_prediction=pred_num,
                                relative_error=rel_err,
                                within_tolerance=within_tol,
                            )
                        )

                    pbar.update(len(batch))
        finally:
            tokenizer.padding_side = orig_padding_side

        total_elapsed = time.perf_counter() - eval_start_time
        total_eval_samples = len(samples)

        mean_em = sum(exact_matches) / total_eval_samples if total_eval_samples else 0.0
        mean_num_em = (
            sum(numeric_exact_matches) / total_eval_samples if total_eval_samples else 0.0
        )
        mean_f1 = sum(f1_scores) / total_eval_samples if total_eval_samples else 0.0
        mean_rouge_l = sum(rouge_l_scores) / total_eval_samples if total_eval_samples else 0.0

        tol_acc_5pct = within_5pct_count / total_eval_samples if total_eval_samples else 0.0
        tol_acc_1pct = within_1pct_count / total_eval_samples if total_eval_samples else 0.0
        tol_acc_custom = (
            within_custom_tol_count / total_eval_samples if total_eval_samples else 0.0
        )
        sign_acc = sign_match_count / len(relative_errors) if relative_errors else 0.0
        parseable_rate = parseable_count / total_eval_samples if total_eval_samples else 0.0

        mre = statistics.median(relative_errors) if relative_errors else None
        mape = statistics.mean(relative_errors) if relative_errors else None

        # Quality Gate: prioritize exact match & tolerance accuracy over F1 for math
        passed_quality_gate = True
        if eval_config.min_exact_match_threshold is not None:
            passed_quality_gate = passed_quality_gate and (
                mean_em >= eval_config.min_exact_match_threshold
            )
        if eval_config.min_tolerance_accuracy_threshold is not None:
            passed_quality_gate = passed_quality_gate and (
                tol_acc_custom >= eval_config.min_tolerance_accuracy_threshold
            )
        if (
            eval_config.min_exact_match_threshold is None
            and eval_config.min_tolerance_accuracy_threshold is None
            and eval_config.min_f1_threshold is not None
        ):
            passed_quality_gate = mean_f1 >= eval_config.min_f1_threshold

        avg_latency = (
            sum(sample_latencies_ms) / len(sample_latencies_ms)
            if sample_latencies_ms
            else 0.0
        )
        throughput = total_generated_tokens / total_elapsed if total_elapsed > 0 else 0.0

        p50_ttft = statistics.median(ttft_measurements_ms) if ttft_measurements_ms else None
        p95_ttft = (
            self._percentile(ttft_measurements_ms, 95) if ttft_measurements_ms else None
        )
        p50_tpot = statistics.median(tpot_measurements_ms) if tpot_measurements_ms else None
        p95_tpot = (
            self._percentile(tpot_measurements_ms, 95) if tpot_measurements_ms else None
        )

        peak_vram_mb: float | None = None
        if torch.cuda.is_available() and device.type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        custom_metrics: dict[str, float] = {
            "error_bucket_exact": float(bucket_exact),
            "error_bucket_under_1pct": float(bucket_under_1pct),
            "error_bucket_1_to_5pct": float(bucket_1_to_5pct),
            "error_bucket_5_to_20pct": float(bucket_5_to_20pct),
            "error_bucket_over_20pct": float(bucket_over_20pct),
            "error_bucket_unparseable": float(bucket_unparseable),
        }

        metric_scores = MetricScores(
            exact_match=round(mean_em, 4),
            numeric_exact_match=round(mean_num_em, 4),
            f1_score=round(mean_f1, 4),
            rouge_l=round(mean_rouge_l, 4),
            tolerance_accuracy_5pct=round(tol_acc_5pct, 4),
            tolerance_accuracy_1pct=round(tol_acc_1pct, 4),
            sign_accuracy=round(sign_acc, 4),
            parseable_number_rate=round(parseable_rate, 4),
            median_relative_error=round(mre, 4) if mre is not None else None,
            mean_absolute_percentage_error=round(mape, 4) if mape is not None else None,
            custom_metrics=custom_metrics,
        )

        logger.info(
            "Math evaluation complete: NumericEM=%.4f, EM=%.4f, Tol5%%=%.4f, Parseable=%.4f (Gate: %s)",
            mean_num_em,
            mean_em,
            tol_acc_5pct,
            parseable_rate,
            passed_quality_gate,
        )

        return EvaluationResult(
            experiment_name=experiment_name,
            model_id=model_id,
            task_type=eval_config.task_type,
            eval_split=eval_config.eval_split,
            total_samples=total_eval_samples,
            metrics=metric_scores,
            latency_per_sample_ms=round(avg_latency, 2),
            throughput_tokens_per_sec=round(throughput, 2),
            ttft_ms_p50=round(p50_ttft, 2) if p50_ttft is not None else None,
            ttft_ms_p95=round(p95_ttft, 2) if p95_ttft is not None else None,
            tpot_ms_p50=round(p50_tpot, 2) if p50_tpot is not None else None,
            tpot_ms_p95=round(p95_tpot, 2) if p95_tpot is not None else None,
            peak_memory_mb=round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
            passed_quality_gate=passed_quality_gate,
            sample_details=evaluated_samples,
        )

    @staticmethod
    def _percentile(data: list[float], p: float) -> float:
        if not data:
            return 0.0
        sorted_data = sorted(data)
        k = (len(sorted_data) - 1) * (p / 100.0)
        f = int(k)
        c = f + 1
        if c < len(sorted_data):
            return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])
        return sorted_data[f]

    @staticmethod
    def _format_prompt(prompt: str, tokenizer: Any) -> str:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                messages = [{"role": "user", "content": prompt}]
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:  # noqa: BLE001
                logger.debug("Chat template formatting unavailable; falling back to raw prompt.")
                return prompt
        return prompt

    @staticmethod
    def normalize_text(text: str) -> str:
        text = text.lower()
        text = "".join(ch for ch in text if ch not in set(string.punctuation))
        return " ".join(text.split())

    @classmethod
    def compute_exact_match(cls, prediction: str, ground_truth: str) -> float:
        return 1.0 if cls.normalize_text(prediction) == cls.normalize_text(ground_truth) else 0.0

    @classmethod
    def compute_token_f1(cls, prediction: str, ground_truth: str) -> float:
        pred_tokens = cls.normalize_text(prediction).split()
        truth_tokens = cls.normalize_text(ground_truth).split()
        if not pred_tokens or not truth_tokens:
            return 1.0 if pred_tokens == truth_tokens else 0.0
        common = collections.Counter(pred_tokens) & collections.Counter(truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        prec = num_same / len(pred_tokens)
        rec = num_same / len(truth_tokens)
        return (2 * prec * rec) / (prec + rec)

    @classmethod
    def compute_rouge_l(cls, prediction: str, ground_truth: str) -> float:
        pred_tokens = cls.normalize_text(prediction).split()
        truth_tokens = cls.normalize_text(ground_truth).split()
        m, n = len(truth_tokens), len(pred_tokens)
        if m == 0 or n == 0:
            return 0.0
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if truth_tokens[i - 1] == pred_tokens[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        lcs = dp[m][n]
        if lcs == 0:
            return 0.0
        prec = lcs / n
        rec = lcs / m
        return (2 * prec * rec) / (prec + rec)
