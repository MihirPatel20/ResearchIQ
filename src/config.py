"""Shared environment settings and repository-relative paths."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
CHROMA_DB_PATH = ROOT / os.getenv("CHROMA_DB_PATH", "chroma_db")
IMAGE_DIR = ROOT / os.getenv("IMAGE_OUTPUT_DIR", "data/images")
CATALOGUE_PATH = ROOT / os.getenv("CATALOGUE_PATH", "data/catalogue.json")
CAPTION_CACHE_PATH = ROOT / os.getenv("CAPTION_CACHE_PATH", "data/caption_cache.json")
MANIFEST_PATH = CHROMA_DB_PATH / "index_manifest.json"
COLLECTION = "researchiq_chunks"
MOCK = os.getenv("RESEARCHIQ_MOCK", "0") == "1"


def to_abs(rel: str | Path) -> Path:
    return ROOT / rel


def to_rel(path: str | Path) -> str:
    return to_abs(path).resolve().relative_to(ROOT).as_posix()
