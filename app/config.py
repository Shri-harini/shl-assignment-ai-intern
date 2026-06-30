"""Configuration for the SHL Assessment Recommender."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_POWERFUL = os.getenv("MODEL_POWERFUL", "llama-3.3-70b-versatile")
MODEL_LIGHT = os.getenv("MODEL_LIGHT", "llama-3.1-8b-instant")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# Legacy sentence-transformers names mapped to fastembed model IDs.
FASTEMBED_MODEL_ALIASES = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}


def fastembed_model_name() -> str:
    return FASTEMBED_MODEL_ALIASES.get(EMBEDDING_MODEL, EMBEDDING_MODEL)
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "30"))
TOP_K_RECOMMEND = int(os.getenv("TOP_K_RECOMMEND", "10"))

CATALOG_PATH = os.getenv(
    "CATALOG_PATH",
    str(ROOT_DIR / "data" / "catalog.json"),
)

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
