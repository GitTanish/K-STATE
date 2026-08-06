import os
import math

def get_acceptable_pages(page_ranges):
    """Parses expected_page_ranges into a flat set of acceptable pages."""
    acceptable = set()
    for start, end in page_ranges:
        for p in range(start, end + 1):
            acceptable.add(p)
    return acceptable

def get_doc_info(doc):
    book = os.path.basename(doc.metadata.get('source', '')).replace('.pdf', '')
    page = doc.metadata.get('page', -1) + 1  # 1-indexed
    return book, page

def is_chunk_relevant(doc, expected_book, acceptable_pages):
    book, page = get_doc_info(doc)
    return expected_book.lower() in book.lower() and page in acceptable_pages

def get_total_relevant_chunks(all_chunks, expected_book, acceptable_pages):
    count = 0
    for chunk in all_chunks:
        if is_chunk_relevant(chunk, expected_book, acceptable_pages):
            count += 1
    return max(1, count)

def determine_failure_type(docs, expected_book, acceptable_pages):
    if not docs:
        return "Retrieval Failure (Empty)"
    
    top_doc = docs[0]
    book, page = get_doc_info(top_doc)
    
    if expected_book.lower() not in book.lower():
        return "Retrieval Failure (Wrong Book)"
    elif page not in acceptable_pages:
        return "Partial Success (Wrong Page)"
    return "Unknown Retrieval Failure"

def calculate_metrics(retrieved_docs, expected_book, acceptable_pages, total_rel_chunks, k):
    relevant_chunks = sum(1 for doc in retrieved_docs[:k] if is_chunk_relevant(doc, expected_book, acceptable_pages))
    
    chunk_recall = relevant_chunks / total_rel_chunks
    precision = relevant_chunks / k
    
    # Page Hit@k: Did we retrieve ANY chunk from the acceptable pages?
    retrieved_pages = set()
    for doc in retrieved_docs[:k]:
        b, p = get_doc_info(doc)
        if expected_book.lower() in b.lower() and p in acceptable_pages:
            retrieved_pages.add(p)
    page_hit = 1.0 if len(retrieved_pages) > 0 else 0.0
    
    mrr = 0.0
    first_rel_rank = -1
    for i, doc in enumerate(retrieved_docs[:k], 1):
        if is_chunk_relevant(doc, expected_book, acceptable_pages):
            mrr = 1.0 / i
            first_rel_rank = i
            break
            
    dcg = sum((1.0 / math.log2(i + 2)) for i, doc in enumerate(retrieved_docs[:k]) if is_chunk_relevant(doc, expected_book, acceptable_pages))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(total_rel_chunks, k)))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    return {
        "precision": precision, "chunk_recall": chunk_recall, "page_hit": page_hit,
        "mrr": mrr, "ndcg": ndcg, "first_rel_rank": first_rel_rank
    }
