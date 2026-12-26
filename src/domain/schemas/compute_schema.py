from enum import Enum
from pathlib import Path

from pydantic import BaseModel


class RemoteJobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    UNKNOWN = "unknown"


class RemoteJobResult(BaseModel):
    job_id: str
    remote_job_id: str
    status: RemoteJobStatus
    artifact_path: Path | None = None
    error_message: str | None = None
