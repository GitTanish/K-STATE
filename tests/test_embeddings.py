"""Embedding smoke test for basic concepts."""

from graph import DocEvalScore, doc_eval_prompt, hybrid_retriever, llm_router


def test_batch_norm_embedding() -> None:
    query = "What is batch normalization?"
    docs = hybrid_retriever.hybrid_search(query)
    assert docs, "No documents retrieved"

    first_chunk = docs[0].page_content.lower()
    relevant_terms = ["batch", "normalization", "input", "layer"]

    score = sum(1 for term in relevant_terms if term in first_chunk) / len(relevant_terms)
    assert score > 0.5, f"Batch norm not retrieved properly. Top chunk: {first_chunk[:200]}"

    eval_result = llm_router.invoke_prompt(
        doc_eval_prompt,
        {"question": query, "chunk": docs[0].page_content},
        structured_model=DocEvalScore,
    )
    assert eval_result.score > 0.7, f"Evaluator gave low score {eval_result.score}"
