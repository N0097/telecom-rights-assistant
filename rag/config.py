"""All tunable settings in one place (these are the knobs you justify in the viva)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"      # our curated, sourced notes (markdown with front matter)
RAW_DIR = ROOT / "data" / "raw"        # optional: drop extra PDFs / .txt / .md here
INDEX_DIR = ROOT / "index"             # built vector index lives here

# Minimal .env loader (so local runs can keep the API key in a .env file).
_env = ROOT / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# ---- Chunking -------------------------------------------------------------
# ~800 characters is roughly 150-200 tokens: small enough to be about ONE idea,
# large enough to keep a full rule + its numbers together. Overlap keeps a
# sentence that straddles a boundary retrievable from either side.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# ---- Embeddings -----------------------------------------------------------
# all-MiniLM-L6-v2: 384-dim, fast, free, runs locally on CPU (no API key).
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---- Retrieval ------------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", 5))
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "dense")    # dense | hybrid | sparse  (dense won on our test set: Hit@5 52/52, MRR 0.921 vs hybrid 50/52, 0.897)
# Cosine similarity of the BEST chunk must reach this value, else we decline
# without even calling the LLM. Calibrate with `python -m eval.run_eval --scores`.
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.30))

# ---- Generation -----------------------------------------------------------
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "final")   # v1 | v2 | final
QUERY_GATE = os.getenv("QUERY_GATE", "1") == "1"        # LLM topic check + English query rewrite
MAX_QUESTION_CHARS = 500

DECLINE_MESSAGE = (
    "I can't answer that from my sources, and I don't guess. I cover mobile and internet "
    "services in India from TRAI and DoT documents: switching operator, spam and fraud calls, "
    "complaints, network quality, plans and recharges, roaming, SIM cards and eSIM, lost phones, "
    "5G, VoLTE and Wi-Fi calling, and the telecom law. Try one of the questions below, or rephrase."
)
