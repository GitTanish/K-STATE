import asyncio
import hashlib
import json
import logging
import os
import pickle
import re
from typing import Any, Callable, Dict, List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from config import config

logger = logging.getLogger(__name__)


def build_chunks(books_dir: str) -> List[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not os.path.isdir(books_dir):
        raise RuntimeError(f"Books directory not found: {books_dir}")

    pdf_files = sorted(
        f for f in os.listdir(books_dir) if f.lower().endswith(".pdf")
    )
    if not pdf_files:
        raise RuntimeError(f"No PDF files found in {books_dir}")

    docs: List[Document] = []
    for pdf in pdf_files:
        docs.extend(PyPDFLoader(os.path.join(books_dir, pdf)).load())

    chunks = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=1000,
        chunk_overlap=200,
    ).split_documents(docs)

    for d in chunks:
        d.page_content = d.page_content.encode("utf-8", errors="ignore").decode("utf-8", "ignore")

    return chunks


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def load_chunks() -> List[Document]:
    if os.path.exists(config.chunks_persist_path):
        with open(config.chunks_persist_path, "rb") as handle:
            return pickle.load(handle)

    chunks = build_chunks(config.books_dir)
    with open(config.chunks_persist_path, "wb") as handle:
        pickle.dump(chunks, handle)
    return chunks


def load_bm25(chunks: List[Document]) -> BM25Okapi:
    if os.path.exists(config.bm25_persist_path):
        with open(config.bm25_persist_path, "rb") as handle:
            return pickle.load(handle)

    tokenized = [tokenize_text(d.page_content) for d in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(config.bm25_persist_path, "wb") as handle:
        pickle.dump(bm25, handle)
    return bm25


def load_vector_store(embeddings) -> Tuple[FAISS, List[Document], BM25Okapi]:
    if os.path.exists(config.faiss_persist_dir):
        vector_store = FAISS.load_local(
            config.faiss_persist_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        chunks = load_chunks()
        bm25 = load_bm25(chunks)
        return vector_store, chunks, bm25

    chunks = load_chunks()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(config.faiss_persist_dir)
    bm25 = load_bm25(chunks)
    return vector_store, chunks, bm25


def get_doc_hash(doc: Document) -> str:
    """Generates a deterministic MD5 hex signature for a document chunk.

    Incorporates source metadata (e.g. source file + page number) in addition
    to page_content, so that chunks with genuinely identical text but drawn
    from different source locations (e.g. repeated boilerplate/license pages
    across different PDFs) are not silently treated as the same document.
    """
    source = str(doc.metadata.get("source", ""))
    page = str(doc.metadata.get("page", ""))
    signature = f"{source}|{page}|{doc.page_content}"
    return hashlib.md5(signature.encode("utf-8")).hexdigest()


class HybridRetriever:
    def __init__(self, vector_store: FAISS, chunks: List[Document], bm25: BM25Okapi):
        self.vector_store = vector_store
        self.chunks = chunks
        self.k = config.hybrid_candidates
        self.bm25 = bm25

    def _tokenize(self, text: str) -> List[str]:
        return tokenize_text(text)

    def hybrid_search(self, query: str) -> List[Document]:
        dense_results = self.vector_store.similarity_search_with_score(query, k=self.k)

        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_results = sorted(
            enumerate(bm25_scores),
            key=lambda x: x[1],
            reverse=True,
        )[: self.k]

        return self._rrf_fusion(dense_results, sparse_results)

    def dense_search(self, query: str, k: int | None = None) -> List[Document]:
        target_k = k or config.top_k
        return self.vector_store.similarity_search(query, k=target_k)

    def sparse_search(self, query: str, k: int | None = None) -> List[Document]:
        target_k = k or config.top_k
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_results = sorted(
            enumerate(bm25_scores),
            key=lambda x: x[1],
            reverse=True,
        )[:target_k]
        return [self.chunks[idx] for idx, _score in sparse_results]

    def _rrf_fusion(
        self,
        dense_results: List[Tuple[Document, float]],
        sparse_results: List[Tuple[int, float]],
        k: int = 60,
    ) -> List[Document]:
        scores: Dict[str, float] = {}
        docs_by_id: Dict[str, Document] = {}

        # Use deterministic MD5 hashing (content + source metadata) to prevent
        # both title/header rank collisions and cross-document content collisions.
        for rank, (doc, _score) in enumerate(dense_results):
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            docs_by_id[doc_id] = doc

        for rank, (idx, _score) in enumerate(sparse_results):
            doc = self.chunks[idx]
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = doc

        sorted_docs = sorted(
            [(docs_by_id[doc_id], scores[doc_id]) for doc_id in scores.keys()],
            key=lambda x: x[1],
            reverse=True,
        )

        return [doc for doc, _ in sorted_docs[: config.top_k]]


class AgenticSearchLoop:
    """
    Multi-turn agentic search with query decomposition and self-editing.
    Implements: Decompose -> Async Parallel Local/Web Retrieval -> Incremental Edit -> Repeat
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        web_search_func: Callable[[str], List[Document]],
        llm_router,
        max_turns: int = 3,
        max_concurrent_subqueries: int = 4,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.web_search = web_search_func
        self.llm_router = llm_router
        self.max_turns = max_turns

        # Bounds how many subqueries can run their local+web retrieval
        # concurrently within a single turn, preventing unbounded fan-out
        # (thread pool / network connection exhaustion) when the LLM
        # decomposes a question into many subqueries.
        self._subquery_semaphore = asyncio.Semaphore(max_concurrent_subqueries)

        self.decompose_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert at breaking down complex questions into sub-questions.\n"
                    "For the given question, generate 2-3 specific sub-questions that would help answer it.\n"
                    "Each sub-question should be:\n"
                    "- Independent and searchable\n"
                    "- Covering different aspects of the original question\n"
                    "- Specific enough to get targeted information\n\n"
                    "Output as JSON: {{\"subqueries\": [\"subquery1\", \"subquery2\", ...]}}",
                ),
                ("human", "Question: {question}\nPrevious answers (if any): {previous}"),
            ]
        )

        self.edit_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a context editor. Remove irrelevant or redundant information.\n"
                    "Keep only sentences that directly help answer: {original_question}\n\n"
                    "Rules:\n"
                    "- Remove off-topic sentences\n"
                    "- Remove contradictory information\n"
                    "- Keep factual, relevant statements\n"
                    "- Maintain chronological order if present",
                ),
                ("human", "Current context:\n{context}"),
            ]
        )

        self.eval_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Rate if the current context can answer the question:\n"
                    "- \"COMPLETE\": Can answer fully\n"
                    "- \"PARTIAL\": Can answer partially, need more\n"
                    "- \"INSUFFICIENT\": Cannot answer, need different information\n\n"
                    "Output as JSON: {{\"status\": \"COMPLETE|PARTIAL|INSUFFICIENT\", "
                    "\"missing\": \"what's missing\", \"confidence\": 0.0-1.0}}",
                ),
                ("human", "Question: {question}\nCurrent context:\n{context}"),
            ]
        )

    def decompose_question(self, question: str, previous_answers: str = "") -> List[str]:
        try:
            raw = self.llm_router.invoke_text(
                self.decompose_prompt,
                {"question": question, "previous": previous_answers},
            )
            data = json.loads(raw)
            return data.get("subqueries", [question])
        except Exception:
            return [question]

    def self_edit_context(self, context: str, original_question: str) -> str:
        if not context:
            return ""
        try:
            return self.llm_router.invoke_text(
                self.edit_prompt,
                {"original_question": original_question, "context": context},
            )
        except Exception:
            return context

    def evaluate_context(self, question: str, context: str) -> Dict[str, Any]:
        try:
            class EvalResult(BaseModel):
                status: str
                missing: str
                confidence: float

            result = self.llm_router.invoke_prompt(
                self.eval_prompt,
                {"question": question, "context": context},
                structured_model=EvalResult,
            )
            return {
                "status": result.status,
                "missing": result.missing,
                "confidence": result.confidence,
            }
        except Exception:
            return {"status": "PARTIAL", "missing": "Unable to evaluate", "confidence": 0.5}

    async def _async_fetch_subquery(self, sq: str) -> List[Document]:
        """Overlaps CPU hybrid search and network web search concurrently within
        individual threads, bounded by a semaphore so a large subquery fan-out
        can't exhaust the thread pool or open unbounded network connections."""
        async with self._subquery_semaphore:
            local_task = asyncio.to_thread(self.hybrid_retriever.hybrid_search, sq)
            web_task = asyncio.to_thread(self.web_search, sq)

            local_docs, web_docs = await asyncio.gather(local_task, web_task)
            return local_docs + web_docs

    async def agentic_search(self, question: str, initial_docs: List[Document] = None) -> Dict[str, Any]:
        """Native asynchronous engine running safe sequential inference gates alongside concurrent IO work."""
        all_docs = list(initial_docs) if initial_docs else []
        context = "\n\n".join([d.page_content for d in all_docs])
        previous_subqueries: List[str] = []

        seen_hashes = {get_doc_hash(d) for d in all_docs}

        # Defaults used if max_turns <= 0, so the loop body never executes
        # and `turn`/`eval_result` are still well-defined below.
        turn = 0
        eval_result: Dict[str, Any] = {
            "status": "INSUFFICIENT",
            "missing": "No search turns were run (max_turns <= 0)",
            "confidence": 0.0,
        }

        for turn in range(1, self.max_turns + 1):
            eval_result = self.evaluate_context(question, context)
            if eval_result["status"] == "COMPLETE" and eval_result["confidence"] > 0.7:
                break

            missing_info = eval_result.get("missing", "")
            decompose_input = f"Original: {question}\nMissing: {missing_info}"

            subqueries = self.decompose_question(decompose_input, "\n".join(previous_subqueries[-3:]))
            previous_subqueries.extend(subqueries)

            # Concurrent fan-out across all subqueries, bounded by the semaphore
            # inside _async_fetch_subquery.
            tasks = [self._async_fetch_subquery(sq) for sq in subqueries]

            # Allow individual request failures to bleed through safely without crashing the run
            fanned_results = await asyncio.gather(*tasks, return_exceptions=True)

            fresh_turn_docs: List[Document] = []
            for i, doc_list in enumerate(fanned_results):
                if isinstance(doc_list, Exception):
                    logger.warning(
                        "Subquery task '%s' failed with exception: %s",
                        subqueries[i],
                        doc_list,
                        exc_info=doc_list,
                    )
                    continue

                for d in doc_list:
                    h = get_doc_hash(d)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        fresh_turn_docs.append(d)
                        all_docs.append(d)

            if fresh_turn_docs:
                # Incremental payload processing boundary
                fresh_context_chunk = "\n\n".join([d.page_content for d in fresh_turn_docs])
                combined_payload = (
                    f"=== CURRENT WORKING CONTEXT ===\n{context}\n\n"
                    f"=== NEW EVIDENCE ===\n{fresh_context_chunk}"
                )
                context = self.self_edit_context(combined_payload, question)

        return {
            "all_docs": all_docs,
            "context": context,
            "turns": turn,
            "evaluation": eval_result,
            "subqueries": previous_subqueries,
        }

    def agentic_search_sync(self, question: str, initial_docs: List[Document] = None) -> Dict[str, Any]:
        """Dedicated synchronous entry point for CLI runs or manual execution scripts."""
        return asyncio.run(self.agentic_search(question, initial_docs))