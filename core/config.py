"""Central configuration. All model names and secrets live here only."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Groq models (verified 2026-12: Llama 3.3/3.1 retired on this account)
MODEL_PRIMARY = "openai/gpt-oss-120b"
MODEL_FALLBACK = "openai/gpt-oss-20b"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()

GITHUB_API_BASE = "https://api.github.com"
CACHE_DIR = PROJECT_ROOT / "cache"
CACHE_TTL_SECONDS = 900  # 15 minutes
REPORTS_DIR = PROJECT_ROOT / "reports"

# Truncation limits (protect LLM context / Groq free quota)
MAX_TREE_ENTRIES = 200
MAX_FILE_CHARS = 8000
MAX_DIFF_CHARS = 8000
MAX_LIST_ITEMS = 30
MAX_BODY_CHARS = 2000
