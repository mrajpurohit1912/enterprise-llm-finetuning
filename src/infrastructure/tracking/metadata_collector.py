"""
src/infrastructure/tracking/metadata_collector.py
Collects runtime environment metadata, git provenance, Hugging Face revisions,
deterministic input fingerprints, and streaming artifact SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

from src.domain.schemas.pipeline_run_metadata import EnvironmentMetadata

logger = logging.getLogger(__name__)

_CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MiB streaming hash buffer
_SKIP_DIR_PREFIXES = ("checkpoint-",)


def _get_package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_git_command(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        output = completed.stdout.strip()
        return output or None
    except (subprocess.SubprocessError, OSError):
        return None


def collect_environment_metadata(repo_dir: Path | None = None) -> EnvironmentMetadata:
    """Capture git VCS, Python/ML library versions, GPU hardware, and hostname."""
    git_commit = _run_git_command(["rev-parse", "HEAD"], cwd=repo_dir)
    git_branch = _run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir)
    git_status = _run_git_command(["status", "--porcelain"], cwd=repo_dir)
    git_dirty = bool(git_status)

    torch_version = _get_package_version("torch")
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_count = 0
    gpu_vram_gb: float | None = None

    try:
        import torch

        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception as exc:  # noqa: BLE001
        logger.debug("CUDA environment probe unavailable: %s", exc)

    return EnvironmentMetadata(
        git_commit=git_commit,
        git_branch=git_branch,
        git_dirty=git_dirty,
        python_version=platform.python_version(),
        torch_version=torch_version,
        cuda_version=cuda_version,
        transformers_version=_get_package_version("transformers"),
        peft_version=_get_package_version("peft"),
        trl_version=_get_package_version("trl"),
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        gpu_vram_gb=gpu_vram_gb,
        hostname=socket.gethostname(),
    )


def resolve_hf_model_revision(model_id: str) -> str | None:
    """Best-effort lookup of the exact Hugging Face model commit SHA."""
    if not model_id or Path(model_id).exists():
        return None
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id, timeout=5).sha
    except Exception:  # noqa: BLE001
        return None


def resolve_hf_dataset_revision(dataset_id: str, source: str) -> str | None:
    """Best-effort lookup of the exact Hugging Face dataset commit SHA."""
    if source != "huggingface" or not dataset_id or Path(dataset_id).exists():
        return None
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(dataset_id, timeout=5).sha
    except Exception:  # noqa: BLE001
        return None


def compute_input_fingerprint(
    resolved_config: dict[str, Any],
    git_commit: str | None,
    model_revision: str | None,
    dataset_revision: str | None,
) -> str:
    """
    Compute a deterministic SHA-256 hash representing the run's inputs.
    Two identical executions receive different run_ids but the same input_fingerprint.
    """
    payload = {
        "resolved_config": resolved_config,
        "git_commit": git_commit,
        "model_revision": model_revision,
        "dataset_revision": dataset_revision,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_file_sha256(file_path: Path) -> str:
    """Stream-hash a single file in fixed chunks to keep memory usage flat."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def compute_artifact_checksums(
    run_dir: Path,
    exclude_files: set[str] | None = None,
) -> dict[str, str]:
    """
    Hash produced artifacts in run_dir, excluding mutable tracking JSONs,
    temporary files, and intermediate trainer checkpoint-* directories.
    """
    excluded = (
        exclude_files
        if exclude_files is not None
        else {"run_state.json", "manifest.json"}
    )
    checksums: dict[str, str] = {}

    if not run_dir.exists():
        return checksums

    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(run_dir)
        if any(part.startswith(_SKIP_DIR_PREFIXES) for part in rel.parts):
            continue
        if rel.as_posix() in excluded or path.suffix == ".tmp":
            continue
        checksums[rel.as_posix()] = compute_file_sha256(path)

    return checksums


__all__ = [
    "collect_environment_metadata",
    "compute_artifact_checksums",
    "compute_file_sha256",
    "compute_input_fingerprint",
    "resolve_hf_dataset_revision",
    "resolve_hf_model_revision",
]
