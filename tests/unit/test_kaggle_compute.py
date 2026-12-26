"""
tests/unit/test_kaggle_compute.py
Unit tests verifying Kaggle API client, kernel builder, provider, and factory using unittest.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.domain.exceptions import ConfigurationError, RemoteComputeError
from src.domain.schemas.compute_schema import RemoteJobStatus
from src.infrastructure.compute.kaggle.client import KaggleApiClient
from src.infrastructure.compute.kaggle.kernel_builder import (
    KaggleKernelBuilder,
    _is_host_managed_package,
)
from src.infrastructure.compute.kaggle.provider import KaggleComputeProvider
from src.infrastructure.factories.compute_factory import ComputeProviderFactory


class TestKaggleApiClient(unittest.TestCase):
    def test_credential_discovery_from_env(self):
        with patch.dict(os.environ, {"KAGGLE_USERNAME": "test_user", "KAGGLE_KEY": "test_key"}):
            client = KaggleApiClient()
            self.assertEqual(client.username, "test_user")

    def test_push_kernel_missing_metadata(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            client = KaggleApiClient(username="user", key="key")
            with self.assertRaises(RemoteComputeError) as ctx:
                client.push_kernel(Path(tmp_dir))
            self.assertIn("kernel-metadata.json not found", str(ctx.exception))

    @patch("subprocess.run")
    def test_push_kernel_success(self, mock_run):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            meta_file = tmp_path / "kernel-metadata.json"
            meta_file.write_text(json.dumps({"id": "test_user/test-slug"}), encoding="utf-8")

            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="Kernel https://www.kaggle.com/code/test_user/test-slug successfully pushed",
                stderr="",
            )

            client = KaggleApiClient(username="test_user", key="test_key")
            remote_id = client.push_kernel(tmp_path)
            self.assertEqual(remote_id, "test_user/test-slug")

    @patch("subprocess.run")
    def test_get_status_mapping(self, mock_run):
        client = KaggleApiClient(username="test_user", key="test_key")

        mock_run.return_value = MagicMock(returncode=0, stdout='status: "complete"', stderr="")
        self.assertEqual(client.get_status("test_user/test-slug"), "complete")

        mock_run.return_value = MagicMock(returncode=0, stdout='status: "running"', stderr="")
        self.assertEqual(client.get_status("test_user/test-slug"), "running")

        mock_run.return_value = MagicMock(returncode=0, stdout='status: "queued"', stderr="")
        self.assertEqual(client.get_status("test_user/test-slug"), "queued")

        mock_run.return_value = MagicMock(returncode=0, stdout='status: "error"', stderr="")
        self.assertEqual(client.get_status("test_user/test-slug"), "error")

        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Kernel not found")
        self.assertEqual(client.get_status("test_user/test-slug"), "unknown")


class TestKaggleKernelBuilder(unittest.TestCase):
    def test_sanitize_slug(self):
        slug = KaggleKernelBuilder.sanitize_slug(
            "gemma-3-1b_flare-finqa_qlora-r16_20261002_155950_very_long_experiment_name"
        )
        self.assertLessEqual(len(slug), 45)
        self.assertNotIn("_", slug)
        self.assertTrue(slug.islower() or "-" in slug)

    def test_build_package_success(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            builder = KaggleKernelBuilder()
            config_path = tmp_path / "test_config.yaml"
            config_path.write_text("experiment:\n  name: 'unit_test'", encoding="utf-8")

            output_dir = tmp_path / "output_package"
            builder.build_package(
                experiment_name="unit_test_run",
                config_path=config_path,
                output_dir=output_dir,
                username="test_kaggle_user",
            )

            self.assertTrue((output_dir / "worker.py").exists())
            self.assertTrue((output_dir / "finetuning_config.yaml").exists())
            lock_file = output_dir / "requirements-kaggle.lock.txt"
            self.assertTrue(lock_file.exists())
            pkg_lines = [
                line for line in lock_file.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")
            ]
            self.assertTrue(any(line.startswith("transformers==") for line in pkg_lines))
            self.assertTrue(any(line.startswith("peft==") for line in pkg_lines))
            self.assertFalse(any(line.startswith("torch==") for line in pkg_lines))
            self.assertFalse(any(line.startswith("triton==") for line in pkg_lines))
            self.assertFalse(any(line.startswith("nvidia-") for line in pkg_lines))
            self.assertFalse(any(line.startswith("cuda-") for line in pkg_lines))

            worker_text = (output_dir / "worker.py").read_text(encoding="utf-8")
            self.assertIn("requirements-kaggle.lock.txt", worker_text)
            self.assertIn("--no-deps", worker_text)
            self.assertIn("torchao", worker_text)
            self.assertIn("Preflight OK", worker_text)
            self.assertNotIn("dependencies = [", worker_text)

            meta_file = output_dir / "kernel-metadata.json"
            self.assertTrue(meta_file.exists())

            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(metadata["id"], "test_kaggle_user/unit-test-run")
            self.assertTrue(metadata["enable_gpu"])
            self.assertTrue(metadata["enable_internet"])

    def test_host_managed_package_filter(self):
        self.assertTrue(_is_host_managed_package("torch==2.13.0"))
        self.assertTrue(_is_host_managed_package("triton==3.7.1 ; sys_platform == 'linux'"))
        self.assertTrue(_is_host_managed_package("nvidia-cublas==13.1.1.3 ; sys_platform == 'linux'"))
        self.assertTrue(_is_host_managed_package("cuda_toolkit==13.0.3.0"))
        self.assertFalse(_is_host_managed_package("torchao==0.16.1"))
        self.assertFalse(_is_host_managed_package("torchmetrics==1.0.0"))
        self.assertFalse(_is_host_managed_package("transformers==5.19.0"))

    def test_export_requirements_missing_lockfile_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            builder = KaggleKernelBuilder(lockfile_path=Path(tmp_dir) / "missing.lock")
            with self.assertRaises(RemoteComputeError) as ctx:
                builder.export_kaggle_requirements()
            self.assertIn("Lockfile not found", str(ctx.exception))

    def test_build_package_does_not_embed_secrets(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            builder = KaggleKernelBuilder()
            config_path = tmp_path / "test_config.yaml"
            config_path.write_text("experiment:\n  name: 'secret_test'", encoding="utf-8")

            output_dir = tmp_path / "output_package"
            hf_sentinel = "hf_TEST_SENTINEL_DO_NOT_EMBED"
            wandb_sentinel = "wandb_TEST_SENTINEL_DO_NOT_EMBED"

            with patch.dict(
                os.environ,
                {"HF_TOKEN": hf_sentinel, "WANDB_API_KEY": wandb_sentinel},
            ):
                builder.build_package(
                    experiment_name="secret_test_run",
                    config_path=config_path,
                    output_dir=output_dir,
                    username="test_kaggle_user",
                )

            for file_path in output_dir.iterdir():
                content = file_path.read_text(encoding="utf-8")
                self.assertNotIn(hf_sentinel, content, f"HF_TOKEN leaked into {file_path.name}")
                self.assertNotIn(wandb_sentinel, content, f"WANDB_API_KEY leaked into {file_path.name}")

            worker_text = (output_dir / "worker.py").read_text(encoding="utf-8")
            self.assertIn("UserSecretsClient", worker_text)
            self.assertIn('filter="data"', worker_text)
            self.assertIn("type(exc).__name__", worker_text)
            self.assertIn("returned an empty value", worker_text)
            self.assertNotIn("fallback_hf", worker_text)
            self.assertNotIn("fallback_wandb", worker_text)
            compile(worker_text, "worker.py", "exec")

    def test_build_package_missing_username(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            builder = KaggleKernelBuilder()
            config_path = tmp_path / "test_config.yaml"
            config_path.write_text("test", encoding="utf-8")

            with self.assertRaises(RemoteComputeError) as ctx:
                builder.build_package(
                    experiment_name="run",
                    config_path=config_path,
                    output_dir=tmp_path / "out",
                    username="",
                )
            self.assertIn("username is required", str(ctx.exception))


class TestKaggleComputeProvider(unittest.TestCase):
    def test_provider_name_and_status_mapping(self):
        mock_client = MagicMock()
        mock_builder = MagicMock()
        provider = KaggleComputeProvider(api_client=mock_client, kernel_builder=mock_builder)

        self.assertEqual(provider.provider_name, "kaggle_dual_t4")

        mock_client.get_status.return_value = "complete"
        self.assertEqual(provider.get_status("user/slug"), RemoteJobStatus.COMPLETED)

        mock_client.get_status.return_value = "running"
        self.assertEqual(provider.get_status("user/slug"), RemoteJobStatus.RUNNING)

        mock_client.get_status.return_value = "queued"
        self.assertEqual(provider.get_status("user/slug"), RemoteJobStatus.QUEUED)

        mock_client.get_status.return_value = "error"
        self.assertEqual(provider.get_status("user/slug"), RemoteJobStatus.FAILED)

        mock_client.get_status.return_value = "unknown"
        self.assertEqual(provider.get_status("user/slug"), RemoteJobStatus.UNKNOWN)

    def test_submit_job_flow(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            mock_client = MagicMock()
            mock_client.username = "mock_user"
            mock_client.push_kernel.return_value = "mock_user/test-experiment"

            mock_builder = MagicMock()
            provider = KaggleComputeProvider(
                api_client=mock_client,
                kernel_builder=mock_builder,
                workspace_dir=tmp_path,
            )

            dummy_config = tmp_path / "config.yaml"
            dummy_config.write_text("dummy", encoding="utf-8")

            remote_id = provider.submit_job("test_experiment", dummy_config)
            self.assertEqual(remote_id, "mock_user/test-experiment")
            self.assertTrue(mock_builder.build_package.called)
            self.assertTrue(mock_client.push_kernel.called)


class TestComputeProviderFactory(unittest.TestCase):
    def test_get_registered_provider(self):
        provider = ComputeProviderFactory.get_provider("kaggle")
        self.assertIsInstance(provider, KaggleComputeProvider)
        self.assertEqual(provider.provider_name, "kaggle_dual_t4")

    def test_get_unregistered_provider_raises(self):
        with self.assertRaises(ConfigurationError) as ctx:
            ComputeProviderFactory.get_provider("invalid_provider")
        self.assertIn("Unknown compute provider", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
