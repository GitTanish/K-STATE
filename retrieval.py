import asyncio
import hashlib
import logging
import os
import pickle
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from rank_bm25 import BM25Okapi

from config import config
from models import ContextEvaluationStatus, DecomposedSubqueries
from policy import Stage

logger = logging.getLogger("k_state.retrieval")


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
    # FIXED: Mode changed to "wb" for writing
    with open(config.chunks_persist_path, "wb") as handle:
        pickle.dump(chunks, handle)
    return chunks


def load_bm25(chunks: List[Document]) -> BM25Okapi:
    if os.path.exists(config.bm25_persist_path):
        with open(config.bm25_persist_path, "rb") as handle:
            return pickle.load(handle)

    tokenized = [tokenize_text(d.page_content) for d in chunks]
    bm25 = BM25Okapi(tokenized)
    # FIXED: Mode changed to "wb" for writing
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

        for rank, (doc, _) in enumerate(dense_results):
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            docs_by_id[doc_id] = doc

        for rank, (idx, _) in enumerate(sparse_results):
            doc = self.chunks[idx]
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = doc

        sorted_docs = sorted(
            [(docs_by_id[d_id], scores[d_id]) for d_id in scores.keys()],
            key=lambda x: x[1],
            reverse=True,
        )
        return [doc for doc, _ in sorted_docs[: config.top_k]]


class AgenticSearchLoop:
    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        web_search_func: Callable[[str], Any],
        llm_router: Any,
        max_turns: int = 3,
        max_concurrent_subqueries: int = 4,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.web_search = web_search_func
        self.llm_router = llm_router
        self.max_turns = max_turns
        self._subquery_semaphore = asyncio.Semaphore(max_concurrent_subqueries)

        self.decompose_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert at breaking down complex questions into sub-questions.\nOutput JSON adhering strictly to the schema properties."),
            ("human", "Question: {question}\nPrevious answers (if any): {previous}"),
        ])
        self.edit_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a context editor. Keep only sentences that directly help answer: {original_question}"),
            ("human", "Current context:\n{context}"),
        ])
        self.eval_prompt = ChatPromptTemplate.from_messages([
            ("system", "Rate if the current context can answer the question. Output JSON adhering strictly to the schema properties."),
            ("human", "Question: {question}\nCurrent context:\n{context}"),
        ])

    async def decompose_question(self, question: str, previous_answers: str = "", config_run: Optional[RunnableConfig] = None) -> List[str]:
        try:
            res: DecomposedSubqueries = await self.llm_router.ainvoke_prompt(
                stage=Stage.QUERY_REWRITE,
                prompt=self.decompose_prompt,
                payload={"question": question, "previous": previous_answers},
                structured_model=DecomposedSubqueries,
                config=config_run
            )
            return res.subqueries
        except Exception:
            return [question]

    async def self_edit_context(self, context: str, original_question: str, config_run: Optional[RunnableConfig] = None) -> str:
        if not context:
            return ""
        try:
            return await self.llm_router.ainvoke_text(
                stage=Stage.REFINEMENT,
                prompt=self.edit_prompt,
                payload={"original_question": original_question, "context": context},
                config=config_run
            )
        except Exception:
            return context

    async def evaluate_context(self, question: str, context: str, config_run: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        try:
            res: ContextEvaluationStatus = await self.llm_router.ainvoke_prompt(
                stage=Stage.INTENT,
                prompt=self.eval_prompt,
                payload={"question": question, "context": context},
                structured_model=ContextEvaluationStatus,
                config=config_run
            )
            return {"status": res.status, "missing": res.missing, "confidence": res.confidence}
        except Exception:
            return {"status": "PARTIAL", "missing": "Evaluation failure fallback", "confidence": 0.5}

    async def _async_fetch_subquery(self, sq: str, config_run: Optional[RunnableConfig] = None) -> List[Document]:
        async with self._subquery_semaphore:
            # CPU-bound vector space checks offloaded to worker thread pools safely
            local_task = asyncio.to_thread(self.hybrid_retriever.hybrid_search, sq)
            web_task = self.web_search(sq)

            local_docs, web_docs = await asyncio.gather(local_task, web_task, return_exceptions=True)
            
            out_docs = []
            if not isinstance(local_docs, Exception): out_docs.extend(local_docs)
            if not isinstance(web_docs, Exception): out_docs.extend(web_docs)
            return out_docs

    async def agentic_search(self, question: str, initial_docs: List[Document] = None, config_run: Optional[RunnableConfig] = None) -> Dict[str, Any]:
        all_docs = list(initial_docs) if initial_docs else []
        context = "\n\n".join([d.page_content for d in all_docs])
        previous_subqueries: List[str] = []
        seen_hashes = {get_doc_hash(d) for d in all_docs}

        turn = 0
        eval_result = {"status": "INSUFFICIENT", "missing": "Initial execution initialization.", "confidence": 0.0}

        for turn in range(1, self.max_turns + 1):
            eval_result = await self.evaluate_context(question, context, config_run=config_run)
            if eval_result["status"] == "COMPLETE" and eval_result["confidence"] > 0.7:
                break

            missing_info = eval_result.get("missing", "")
            decompose_input = f"Original: {question}\nMissing: {missing_info}"
            subqueries = await self.decompose_question(decompose_input, "\n".join(previous_subqueries[-3:]), config_run=config_run)
            previous_subqueries.extend(subqueries)

            tasks = [self._async_fetch_subquery(sq, config_run=config_run) for sq in subqueries]
            fanned_results = await asyncio.gather(*tasks, return_exceptions=True)

            fresh_turn_docs: List[Document] = []
            for doc_list in fanned_results:
                if isinstance(doc_list, Exception): continue
                for d in doc_list:
                    h = get_doc_hash(d)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        fresh_turn_docs.append(d)
                        all_docs.append(d)

            if fresh_turn_docs:
                fresh_context_chunk = "\n\n".join([d.page_content for d in fresh_turn_docs])
                combined_payload = f"=== CURRENT WORKING CONTEXT ===\n{context}\n\n=== NEW EVIDENCE ===\n{fresh_context_chunk}"
                context = await self.self_edit_context(combined_payload, question, config_run=config_run)

        return {
            "all_docs": all_docs,
            "context": context,
            "turns": turn,
            "evaluation": eval_result,
            "subqueries": previous_subqueries,
        }