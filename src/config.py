"""Central configuration for the Semantic RAG application."""
import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

# Load the project .env regardless of the terminal's current working directory.
# Existing non-empty environment variables take precedence over values in .env.
load_dotenv(ENV_FILE, override=False)

# Paths
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"

# Embeddings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
QUERY_PREFIX = os.getenv(
    "QUERY_PREFIX",
    "Represent this sentence for searching relevant passages: ",
)

# Chunking (characters)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))

# Groq LLM
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
if not GROQ_API_KEY:
    # Also read the file directly if the shell defines GROQ_API_KEY as an empty string.
    GROQ_API_KEY = (dotenv_values(ENV_FILE).get("GROQ_API_KEY") or "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))


def validate_settings() -> None:
    """Validate local settings before starting an expensive model download."""
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Open the .env file in the project root and "
            "set GROQ_API_KEY=your_new_groq_api_key. Do not add spaces around '='."
        )
    if not GROQ_MODEL:
        raise RuntimeError("GROQ_MODEL cannot be empty.")
    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")
    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
    if TOP_K <= 0:
        raise ValueError("TOP_K must be greater than zero.")
    if MAX_TOKENS <= 0:
        raise ValueError("MAX_TOKENS must be greater than zero.")
