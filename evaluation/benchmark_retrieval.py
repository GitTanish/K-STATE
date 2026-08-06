# evaluation/benchmark_retrieval.py
import os
import sys
import json
import time
import logging
from datetime import datetime

from langchain_huggingface import HuggingFaceEmbeddings

# Ensure parent directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from retrieval import HybridRetriever, load_vector_store
from evaluation.metrics import get_acceptable_pages, is_relevant, calculate_ir_metrics, determine_failure_type
from evaluation.reports import write_summary_csv, write_rankings_csv, generate_summary_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("k_state.eval")

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(EVAL_DIR, "datasets", "books_v1.json")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")


def run_benchmark():
    logger.info("Initializing vector embeddings and indices...")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store, all_chunks, bm25 = load_vector_store(embeddings)
    retriever = HybridRetriever(vector_store, all_chunks, bm25)

    if not os.path.exists(DATASET_PATH):
        logger.error(f"Dataset path not found: {DATASET_PATH}")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        eval_payload = json.load(f)

    dataset_version = eval_payload.get("version", "books_v1")
    eval_data = eval_payload.get("questions", [])

    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(RESULTS_DIR, run_timestamp)
    os.makedirs(run_dir, exist_ok=True)

    methods = [
        ("dense", 5), ("dense", 10), ("dense", 20),
        ("sparse", 5), ("sparse", 10), ("sparse", 20),
        ("hybrid", 5), ("hybrid", 10), ("hybrid", 20)
    ]

    summary_rows = []
    ranking_rows = []
    all_results = []

    for item in eval_data:
        q = item["question"]
        exp_book = item["expected_book"]
        exp_pages = item["expected_pages"]

        acceptable_pages = get_acceptable_pages(exp_pages, config.eval_page_window)
        
        # Calculate total relevant available in chunk corpus
        total_rel = max(1, sum(1 for chunk in all_chunks if is_relevant(chunk, exp_book, acceptable_pages)))

        for method, k in methods:
            start = time.perf_counter()

            if method == "dense":
                docs = retriever.dense_search(q, k=k)
            elif method == "sparse":
                docs = retriever.sparse_search(q, k=k)
            else:
                docs = retriever.hybrid_search(q, k=k)

            latency = (time.perf_counter() - start) * 1000
            metrics = calculate_ir_metrics(docs, exp_book, acceptable_pages, total_rel, k)

            if metrics["recall"] == 0.0:
                failure_type = determine_failure_type(docs, exp_book, acceptable_pages)
            elif metrics["first_relevant_rank"] > 5:
                failure_type = f"Ranking Failure (Rank {metrics['first_relevant_rank']} > 5)"
            else:
                failure_type = "None"

            summary_rows.append([
                item["id"], q, method, k,
                f"{metrics['recall']:.3f}", f"{metrics['precision']:.3f}",
                f"{metrics['mrr']:.3f}", f"{metrics['ndcg']:.3f}",
                f"{latency:.2f}", metrics["first_relevant_rank"], failure_type
            ])

            for rank, doc in enumerate(docs[:k], 1):
                is_rel = is_relevant(doc, exp_book, acceptable_pages)
                book = os.path.basename(doc.metadata.get("source", "")).replace(".pdf", "")
                page = doc.metadata.get("page", -1) + 1
                ranking_rows.append([item["id"], q, method, k, rank, book, page, is_rel])

            all_results.append({
                "Method": method, "K": k, "Recall": metrics["recall"],
                "Precision": metrics["precision"], "MRR": metrics["mrr"],
                "NDCG": metrics["ndcg"], "Latency_ms": latency, "FailureType": failure_type
            })

    # Save output artifacts
    write_summary_csv(os.path.join(run_dir, "summary_metrics.csv"), summary_rows)
    write_rankings_csv(os.path.join(run_dir, "retrieved_rankings.csv"), ranking_rows)

    unique_books_count = len(set(os.path.basename(d.metadata.get("source", "")).replace(".pdf", "") for d in all_chunks))
    summary_json = generate_summary_json(
        all_results=all_results,
        dataset_version=dataset_version,
        dataset_size=len(eval_data),
        config_obj=config,
        total_chunks=len(all_chunks),
        unique_books_count=unique_books_count,
    )

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=4)

    logger.info(f"Benchmark run completed. Results written to: {run_dir}")


if __name__ == "__main__":
    run_benchmark()
