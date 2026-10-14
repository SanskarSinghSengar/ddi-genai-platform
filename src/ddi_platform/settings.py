"""Application settings loaded from TOML with environment overrides."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "app.toml"


@dataclass(frozen=True)
class Settings:
    project_name: str
    seed: int
    device: str
    log_level: str
    log_format: str
    data_dir: Path
    artifacts_dir: Path


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load TOML settings, then apply supported ``DDI_*`` environment overrides."""
    selected_path = Path(config_path or os.getenv("DDI_CONFIG_FILE", DEFAULT_CONFIG))
    if not selected_path.is_absolute():
        selected_path = PROJECT_ROOT / selected_path

    try:
        with selected_path.open("rb") as config_file:
            raw: dict[str, Any] = tomllib.load(config_file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {selected_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML configuration in {selected_path}: {exc}") from exc

    project = raw.get("project", {})
    runtime = raw.get("runtime", {})
    logging = raw.get("logging", {})
    paths = raw.get("paths", {})

    def rooted_path(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    return Settings(
        project_name=str(project.get("name", "ddi-genai-platform")),
        seed=int(project.get("seed", 42)),
        device=os.getenv("DDI_DEVICE", str(runtime.get("device", "auto"))).lower(),
        log_level=os.getenv("DDI_LOG_LEVEL", str(logging.get("level", "INFO"))).upper(),
        log_format=os.getenv("DDI_LOG_FORMAT", str(logging.get("format", "json"))).lower(),
        data_dir=rooted_path(str(paths.get("data", "data"))),
        artifacts_dir=rooted_path(str(paths.get("artifacts", "artifacts"))),
    )
