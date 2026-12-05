"""Central configuration. All model names and secrets live here only."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Groq models (verified 2026-12: Llama 3.3/3.1 retired on this account)
MODEL_PRIMARY = "openai/gpt-oss-120b"
MODEL_FALLBACK = "openai/gpt-oss-20b"

# Output-token budgets. Groq's on-demand tier allows 8,000 TPM and counts the
# requested max_tokens against it, so these must stay small (was 4096, which
# alone reserved over half the per-minute budget on every request).
MAX_RESPONSE_TOKENS = 1500
MAX_CATEGORIZATION_TOKENS = 1024

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()

# LangSmith tracing (opt-in). Tracing is enabled only when explicitly
# requested and an API key is present; otherwise LangChain's automatic
# tracer is disabled so normal runs stay local.
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "repo-intel-agent").strip() or "repo-intel-agent"
LANGSMITH_ENDPOINT = os.getenv(
    "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
).strip() or "https://api.smith.langchain.com"


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


LANGSMITH_TRACING_REQUESTED = _env_bool("LANGSMITH_TRACING") or _env_bool(
    "LANGCHAIN_TRACING_V2"
)
LANGSMITH_TRACING_ENABLED = LANGSMITH_TRACING_REQUESTED and bool(LANGSMITH_API_KEY)

if LANGSMITH_TRACING_ENABLED:
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", LANGSMITH_API_KEY)
    os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)
    os.environ.setdefault("LANGSMITH_ENDPOINT", LANGSMITH_ENDPOINT)
else:
    # Prevent LangChain from auto-enabling a tracer with incomplete config.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

GITHUB_API_BASE = "https://api.github.com"
CACHE_DIR = PROJECT_ROOT / "cache"
CACHE_TTL_SECONDS = 900  # 15 minutes
REPORTS_DIR = PROJECT_ROOT / "reports"
# User-facing PDF downloads ("download X as PDF") land in the OS Downloads
# folder by default, not in reports/. Falls back to REPORTS_DIR if the
# home directory is not writable (see core.pdf).
DOWNLOADS_DIR = Path.home() / "Downloads"
MAX_PDF_ROWS = 500

# Truncation limits (protect LLM context / Groq free quota)
MAX_TREE_ENTRIES = 200
MAX_FILE_CHARS = 8000
MAX_DIFF_CHARS = 8000
MAX_LIST_ITEMS = 30
MAX_BODY_CHARS = 2000
