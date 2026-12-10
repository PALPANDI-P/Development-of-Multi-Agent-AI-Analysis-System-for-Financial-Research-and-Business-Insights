import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
SEED_DIR = DATA_DIR / "seed"        # put 3-4 annual-report PDFs here
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "app.db"

# ---- Local models served by Ollama (no API key, no quota) ----
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_HOST.startswith(("http://", "https://")):      # OLLAMA_HOST=127.0.0.1:11434 style
    OLLAMA_HOST = "http://" + OLLAMA_HOST
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b-instruct")
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))          # prompt+answer window (8 GB Mac friendly)
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "2048"))  # max answer tokens
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "900"))         # seconds; first call also loads the model
LLM_KEEP_ALIVE = os.getenv("LLM_KEEP_ALIVE", "30m")          # keep the model in memory between calls

# Prompt budget: retrieved excerpts are trimmed to fit the model's context window, so Ollama never
# silently truncates the start of a prompt. ~12,000 chars of filing text is ~3-5k tokens.
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))
RESEARCH_MAX_SOURCES = int(os.getenv("RESEARCH_MAX_SOURCES", "12"))

CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))

# Vector collections are named after the embedding model, so vectors from a different model
# (e.g. the old 3072-d Gemini ones in the legacy "filings" collection) are never mixed in.
LEGACY_COLLECTION = "filings"

for d in (SEED_DIR, UPLOAD_DIR, CHROMA_DIR):
    d.mkdir(parents=True, exist_ok=True)

REPORT_DIR = DATA_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
# Minimum seconds between LLM calls. Local models have no rate limit, so the default is 0.
LLM_MIN_INTERVAL = float(os.getenv("LLM_MIN_INTERVAL", "0"))
