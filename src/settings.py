from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = BASE_DIR.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "artifacts"
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class AppSettings:
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    llm_model: str = os.getenv("LLM_MODEL", "deepseek-chat")
    output_dir: Path = DEFAULT_OUTPUT_DIR
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))


SETTINGS = AppSettings()
