from pathlib import Path
"""Run retrieval_metrics against the ALTERNATE (pymupdf_md) index."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Mutate the settings instance BEFORE graph import redirects index loading.
from config import config as cfg

cfg.chunks_persist_path = "./chunks_alt.pkl"
cfg.bm25_persist_path = "./bm25_index_alt.pkl"
cfg.faiss_persist_dir = "./faiss_index_alt"

import retrieval_metrics

retrieval_metrics.main()
