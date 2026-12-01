"""Paths and settings, read from environment / .env."""
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
SANDBOX_DIR = Path(os.getenv("SANDBOX_DIR", ROOT / "sandbox"))

AS_OF_DATE = date.fromisoformat(os.getenv("AS_OF_DATE", "2025-10-31"))

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
