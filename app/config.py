import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class Settings:
    api_base: str
    api_key: str
    llm_model: str
    embed_model: str


settings = Settings(
    api_base=os.getenv("LLM_API_BASE", "https://evren-llmapi.ssyz.org.tr/v1"),
    api_key=os.getenv("LLM_API_KEY", ""),
    llm_model=os.getenv("LLM_MODEL", "qwen3.8-flash-next"),
    embed_model=os.getenv("EMBED_MODEL", "qwen3-embedding-8b"),
)
