import csv
import json
import os
import statistics

def init_csv_writers(summary_path, rankings_path):
    summary_file = open(summary_path, "w", newline="", encoding="utf-8")
    rankings_file = open(rankings_path, "w", newline="", encoding="utf-8")
    
    summary_writer = csv.writer(summary_file)
    summary_writer.writerow([
        "ID", "Question", "Method", "K", "Chunk_Recall@k", "Page_Hit@k", 
        "Precision@k", "MRR", "NDCG", "Latency_ms", "FirstRelRank", 
        "Top1BookMatch", "FailureType"
    ])
    
    rankings_writer = csv.writer(rankings_file)
    rankings_writer.writerow(["ID", "Question", "Method", "K", "Rank", "Book", "Page", "Relevant"])
    
    return summary_file, rankings_file, summary_writer, rankings_writer

def write_summary_row(writer, item, method, k, metrics, latency, top_1_book_match, failure_type):
    writer.writerow([
        item["id"], item["question"], method, k, 
        f"{metrics['chunk_recall']:.3f}", 
        f"{metrics['page_hit']:.3f}",
        f"{metrics['precision']:.3f}", 
        f"{metrics['mrr']:.3f}", 
        f"{metrics['ndcg']:.3f}", 
        f"{latency:.2f}",
        metrics['first_rel_rank'],
        top_1_book_match,
        failure_type
    ])

def write_rankings_row(writer, item, method, k, docs, expected_book, acceptable_pages):
    from metrics import is_chunk_relevant, get_doc_info
    for rank, doc in enumerate(docs[:k], 1):
        is_rel = is_chunk_relevant(doc, expected_book, acceptable_pages)
        b, p = get_doc_info(doc)
        writer.writerow([item["id"], item["question"], method, k, rank, b, p, is_rel])

def print_and_save_summary(all_results, methods, run_dir, config, all_chunks, num_questions):
    print("\n" + "="*60)
    print("RETRIEVAL BENCHMARK SUMMARY")
    print("="*60)

    summary_json_path = os.path.join(run_dir, "summary.json")
    summary_data = {}

    for method, k in methods:
        method_results = [r for r in all_results if r['Method'] == method and r['K'] == k]
        if not method_results: continue
        
        n = len(method_results)
        avg_chunk_recall = sum(r['Chunk_Recall'] for r in method_results) / n
        avg_page_hit = sum(r['Page_Hit'] for r in method_results) / n
        avg_precision = sum(r['Precision'] for r in method_results) / n
        avg_mrr = sum(r['MRR'] for r in method_results) / n
        avg_ndcg = sum(r['NDCG'] for r in method_results) / n
        top1_acc = (sum(r['Top1BookMatch'] for r in method_results) / n) * 100
        
        latencies = sorted([r['Latency_ms'] for r in method_results])
        avg_lat = statistics.mean(latencies)
        
        if len(latencies) > 1:
            q = statistics.quantiles(latencies, n=100, method='inclusive')
            p95_lat = q[94]
            p99_lat = q[98]
        else:
            p95_lat = p99_lat = latencies[0]
        
        failures = [r['FailureType'] for r in method_results if r['FailureType'] != "None"]
        failure_counts = {ft: failures.count(ft) for ft in set(failures)}
        
        print(f"\n[{method.upper()} @ k={k}]")
        print(f"  Chunk Recall@{k}  : {avg_chunk_recall:.3f}")
        print(f"  Page Hit@{k}       : {avg_page_hit:.3f}")
        print(f"  Precision@{k}      : {avg_precision:.3f}")
        print(f"  MRR@{k}             : {avg_mrr:.3f}")
        print(f"  NDCG@{k}            : {avg_ndcg:.3f}")
        print(f"  Top-1 Book Acc    : {top1_acc:.1f}%")
        print(f"  Latency           : Avg: {avg_lat:.2f}ms | P95: {p95_lat:.2f}ms | P99: {p99_lat:.2f}ms")
        
        if failures:
            print(f"  Failures          : {len(failures)}/{n}")
            for ft, count in failure_counts.items():
                print(f"    - {ft}: {count}")
        else:
            print(f"  Failures          : 0/{n}")
            
        summary_data[f"{method}_k{k}"] = {
            "chunk_recall": avg_chunk_recall, "page_hit": avg_page_hit,
            "precision": avg_precision, "mrr": avg_mrr, "ndcg": avg_ndcg,
            "top_1_book_accuracy": top1_acc,
            "latency_avg": avg_lat, "latency_p95": p95_lat, "latency_p99": p99_lat,
            "failures": failure_counts
        }

    unique_books = set(os.path.basename(d.metadata.get('source', '')).replace('.pdf', '') for d in all_chunks)
    summary_data["_metadata"] = {
        "embedding_model": getattr(config, 'embedding_model', "BAAI/bge-small-en-v1.5"),
        "chunk_size": getattr(config, 'chunk_size', 1000),
        "chunk_overlap": getattr(config, 'chunk_overlap', 200),
        "rrf_k_constant": getattr(config, 'rrf_k_constant', 60),
        "books_count": len(unique_books),
        "total_chunks": len(all_chunks),
        "eval_questions": num_questions
    }

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4)
        
    print("\n" + "="*60)
    print(f"Summary JSON saved to: {summary_json_path}")
    print("="*60)
