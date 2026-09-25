"""Build the alternate FAISS store from the already verified alternate chunks."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import config


def main() -> None:
    chunks_path = ROOT / "chunks_alt.pkl"
    output_dir = ROOT / "faiss_index_alt"
    chunks = pickle.loads(chunks_path.read_bytes())
    started = time.perf_counter()
    print(f"loading {len(chunks)} alternate chunks", flush=True)
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(output_dir))
    print(f"alternate FAISS ready in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
