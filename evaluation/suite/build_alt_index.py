from pathlib import Path
"""Bake-off index builder: pymupdf_md backend -> alt persist locations.

Run in background; writes progress to bakeoff_build.log
"""
import pickle
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import config as cfg

cfg.ingest_backend = "pymupdf_md"
cfg.chunks_persist_path = "./chunks_alt.pkl"
cfg.bm25_persist_path = "./bm25_index_alt.pkl"
cfg.faiss_persist_dir = "./faiss_index_alt"

from retrieval import build_chunks_pymupdf_md, tokenize_text


def main():
    t0 = time.perf_counter()
    print("building markdown chunks...", flush=True)
    chunks = build_chunks_pymupdf_md(cfg.books_dir)
    print(f"chunks: {len(chunks)} in {time.perf_counter()-t0:.0f}s", flush=True)

    with open(cfg.chunks_persist_path, "wb") as h:
        pickle.dump(chunks, h)

    t1 = time.perf_counter()
    print("building BM25...", flush=True)
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([tokenize_text(c.page_content) for c in chunks])
    with open(cfg.bm25_persist_path, "wb") as h:
        pickle.dump(bm25, h)
    print(f"BM25 done in {time.perf_counter()-t1:.0f}s", flush=True)

    t2 = time.perf_counter()
    print("embedding + FAISS (CPU)...", flush=True)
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
    print("BAKEOFF INDEX READY", flush=True)


if __name__ == "__main__":
    main()
