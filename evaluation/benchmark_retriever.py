import os
import sys
import json
import time
import logging
from datetime import datetime
from langchain_huggingface import HuggingFaceEmbeddings

# Ensure project root and evaluation folder are in sys.path
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)

from retrieval import HybridRetriever, load_vector_store
from config import config

# Import local modules
from metrics import (
    get_acceptable_pages, get_total_relevant_chunks, calculate_metrics, 
    determine_failure_type, get_doc_info
)
from reports import (
    init_csv_writers, write_summary_row, write_rankings_row, print_and_save_summary
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("k_state.eval")

DATASET_PATH = os.path.join(EVAL_DIR, "datasets", "books_v1.json")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")

def run_benchmark():
    logger.info("Loading vector stores...")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store, all_chunks, bm25 = load_vector_store(embeddings)
    retriever = HybridRetriever(vector_store, all_chunks, bm25)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)["questions"]

    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(RESULTS_DIR, run_timestamp)
    os.makedirs(run_dir, exist_ok=True)
    
    summary_csv_path = os.path.join(run_dir, "summary_metrics.csv")
    rankings_csv_path = os.path.join(run_dir, "retrieved_rankings.csv")
    
    methods = [
        ("dense", 5), ("dense", 10), ("dense", 20),
        ("sparse", 5), ("sparse", 10), ("sparse", 20),
        ("hybrid", 5), ("hybrid", 10), ("hybrid", 20)
    ]

    all_results = []
    summary_file, rankings_file, summary_writer, rankings_writer = init_csv_writers(summary_csv_path, rankings_csv_path)

    try:
        for item in eval_data:
            q = item["question"]
            exp_book = item["expected_book"]
            acceptable_pages = get_acceptable_pages(item["expected_page_ranges"])
            
            total_rel_chunks = get_total_relevant_chunks(all_chunks, exp_book, acceptable_pages)
            
            logger.info(f"Testing Query {item['id']}: {q}")

            for method, k in methods:
                start = time.perf_counter()
                
                if method == "dense":
                    docs = retriever.dense_search(q, k=k)
                elif method == "sparse":
                    docs = retriever.sparse_search(q, k=k)
                else:
                    docs = retriever.hybrid_search(q, k=k)
                    
                latency = (time.perf_counter() - start) * 1000
                metrics = calculate_metrics(docs, exp_book, acceptable_pages, total_rel_chunks, k)
                
                top_doc = docs[0] if docs else None
                top_book, top_page = get_doc_info(top_doc) if top_doc else ("N/A", "N/A")
                top_1_book_match = (exp_book.lower() in top_book.lower()) if top_doc else False
                
                if metrics['chunk_recall'] == 0.0:
                    failure_type = determine_failure_type(docs, exp_book, acceptable_pages)
                elif metrics['first_rel_rank'] > k / 2:
                    failure_type = "Ranking Failure (Correct doc in bottom half)"
                else:
                    failure_type = "None"

                write_summary_row(summary_writer, item, method, k, metrics, latency, top_1_book_match, failure_type)
                write_rankings_row(rankings_writer, item, method, k, docs, exp_book, acceptable_pages)
                
                all_results.append({
                    "Method": method, "K": k, 
                    "Chunk_Recall": metrics['chunk_recall'], "Page_Hit": metrics['page_hit'],
                    "Precision": metrics['precision'], "MRR": metrics['mrr'], 
                    "NDCG": metrics['ndcg'], "Latency_ms": latency, 
                    "Top1BookMatch": top_1_book_match, "FailureType": failure_type
                })
    finally:
        # Ensure files are closed properly
        summary_file.close()
        rankings_file.close()

    # Generate console and JSON summary
    print_and_save_summary(all_results, methods, run_dir, config, all_chunks, len(eval_data))
    
    print(f"\nDetailed Summary CSV saved to: {summary_csv_path}")
    print(f"Detailed Rankings CSV saved to: {rankings_csv_path}")

if __name__ == "__main__":
    run_benchmark()
