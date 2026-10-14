"""Basic configuration, device-selection, and tensor smoke tests."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.device import get_device_info, resolve_device  # noqa: E402
from ddi_platform.logging_config import configure_logging  # noqa: E402
from ddi_platform.settings import load_settings  # noqa: E402


try:
    import torch
except ImportError:  # pragma: no cover - environment setup failure is reported by tests
    torch = None


@unittest.skipIf(torch is None, "PyTorch is unavailable in the active environment")
class Phase0Tests(unittest.TestCase):
    def test_device_modes(self) -> None:
        self.assertEqual(resolve_device("cpu").type, "cpu")
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(resolve_device("auto").type, expected)
        if torch.cuda.is_available():
            self.assertEqual(resolve_device("cuda").type, "cuda")
        else:
            with self.assertRaisesRegex(RuntimeError, "CUDA was explicitly requested"):
                resolve_device("cuda")

    def test_invalid_device_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "auto, cpu, cuda"):
            resolve_device("tpu")

    def test_cpu_tensor_smoke(self) -> None:
        result = torch.tensor([2.0, 3.0], device=resolve_device("cpu")) * 4 + 1
        self.assertEqual(result.tolist(), [9.0, 13.0])
        self.assertEqual(result.device.type, "cpu")

    def test_cuda_tensor_smoke_when_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        result = torch.tensor([2.0, 3.0], device=resolve_device("cuda")) * 4 + 1
        torch.cuda.synchronize()
        self.assertEqual(result.tolist(), [9.0, 13.0])
        self.assertEqual(result.device.type, "cuda")

    def test_device_info(self) -> None:
        info = get_device_info()
        self.assertEqual(info["torch_version"], torch.__version__)
        self.assertEqual(info["cuda_available"], torch.cuda.is_available())
        self.assertIn("device_count", info)

    def test_settings_defaults_and_environment_override(self) -> None:
        settings = load_settings()
        self.assertEqual(settings.project_name, "ddi-genai-platform")
        self.assertEqual(settings.device, os.getenv("DDI_DEVICE", "auto"))
        self.assertTrue(settings.data_dir.is_absolute())
        with patch.dict(os.environ, {"DDI_DEVICE": "cpu", "DDI_LOG_LEVEL": "DEBUG"}):
            overridden = load_settings()
        self.assertEqual(overridden.device, "cpu")
        self.assertEqual(overridden.log_level, "DEBUG")

    def test_logging_configuration(self) -> None:
        configure_logging("INFO", "json")
        configure_logging("WARNING", "text")
        with self.assertRaisesRegex(ValueError, "log_format"):
            configure_logging("INFO", "xml")


if __name__ == "__main__":
    unittest.main()
