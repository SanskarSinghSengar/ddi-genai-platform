"""Print device diagnostics and execute a small tensor operation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.device import get_device_info, resolve_device  # noqa: E402
from ddi_platform.logging_config import configure_logging  # noqa: E402
from ddi_platform.settings import load_settings  # noqa: E402


def main() -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default=settings.device
    )
    args = parser.parse_args()
    configure_logging(settings.log_level, settings.log_format)
    logger = logging.getLogger("ddi_platform.device_check")

    try:
        import torch

        device = resolve_device(args.device)
        result = torch.tensor([2.0, 3.0], device=device) * 4 + 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        report = {
            **get_device_info(),
            "requested_device": args.device,
            "selected_device": str(device),
            "tensor_result": result.cpu().tolist(),
        }
        print(json.dumps(report, indent=2))
        logger.info("Device diagnostic completed", extra={"selected_device": str(device)})
        return 0
    except Exception:
        logger.exception("Device diagnostic failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
