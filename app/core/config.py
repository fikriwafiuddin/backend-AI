"""Application configuration loaded from backend/.env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str
    max_crop_image_bytes: int = 2 * 1024 * 1024  # 2 MB limit for optional crop JPEG

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())


def load_settings(env_path: Path | None = None) -> Settings:
    target_env = env_path or (BACKEND_DIR / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash",
    )
