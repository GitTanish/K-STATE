from pathlib import Path
"""Marker-tier index builder -> chunks_marker.pkl / bm25_index_marker.pkl / faiss_index_marker/"""
import pickle
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os
os.environ.setdefault("TORCH_DEVICE", "cpu")

from config import config as cfg

cfg.ingest_backend = "marker"
cfg.chunks_persist_path = "./chunks_marker.pkl"
cfg.bm25_persist_path = "./bm25_index_marker.pkl"
cfg.faiss_persist_dir = "./faiss_index_marker"

from retrieval import build_chunks_marker, tokenize_text


def main():
    t0 = time.perf_counter()
    print("building marker chunks (downloads Surya models on first run)...", flush=True)
    chunks = build_chunks_marker(cfg.books_dir, mode="fast")
    print(f"chunks: {len(chunks)} in {time.perf_counter()-t0:.0f}s", flush=True)

    with open(cfg.chunks_persist_path, "wb") as h:
        pickle.dump(chunks, h)

    t1 = time.perf_counter()
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([tokenize_text(c.page_content) for c in chunks])
    with open(cfg.bm25_persist_path, "wb") as h:
        pickle.dump(bm25, h)
    print(f"BM25 done in {time.perf_counter()-t1:.0f}s", flush=True)

    t2 = time.perf_counter()
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    emb = HuggingFaceEmbeddings(
        model_name=cfg.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = FAISS.from_documents(chunks, emb)
    vs.save_local(cfg.faiss_persist_dir)
    print(f"FAISS done in {time.perf_counter()-t2:.0f}s", flush=True)
    print("MARKER INDEX READY", flush=True)


if __name__ == "__main__":
    main()
