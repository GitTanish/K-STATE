import asyncio
import hashlib
import logging
import os
import pickle
import re
from pathlib import Path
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


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def _chunk_markdown_pages(pdf_path: str, pages: List[Tuple[int, str]]) -> List[Document]:
    """Shared heading-aware sectioner: [(page_no(1-based), md_text)] -> Documents."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=1000,
        chunk_overlap=150,
    )

    sections: List[Tuple[str, str, int, int]] = []  # (title, text, page_start, page_end)
    cur_title, cur_buf = "Front Matter", []
    cur_start: Optional[int] = None
    cur_end = 0

    def _flush():
        if cur_buf:
            sections.append((cur_title, "\n".join(cur_buf), cur_start or 1, cur_end or 1))

    for page, text in pages:
        try:
            page = int(page)
        except (TypeError, ValueError):
            page = 1
        for line in (text or "").splitlines():
            m = _HEADING_RE.match(line.strip())
            if m:
                _flush()
                cur_title = m.group(2).strip()[:120]
                cur_buf = []
                cur_start, cur_end = page, page
            else:
                if cur_start is None:
                    cur_start = page
                cur_buf.append(line)
                cur_end = page
    _flush()

    out: List[Document] = []
    stem = Path(pdf_path).stem
    for sec_title, sec_text, p_start, p_end in sections:
        body = sec_text.strip()
        if len(body) < 40:
            continue
        for piece in splitter.split_text(body):
            content = (
                f"[{stem} | section: {sec_title} | pp.{p_start}-{p_end}]\n"
                f"{piece}"
            )
            content = content.encode("utf-8", errors="ignore").decode("utf-8", "ignore")
            # BOTH page keys are 0-based. `page_end` used to be stored as the raw
            # 1-based `p_end` while `page` was converted, so the two disagreed by one
            # and every chunk overstated its span by a page. Measured on the shipped
            # index: 0 of 6,721 chunks had page == page_end, which is impossible for a
            # single-page section, and the 525 chunks documented as single-page all
            # claimed a two-page span. For a section printed pp.444-448 the correct
            # 0-based range is 443..447, not 443..448. AUDIT_REPORT.md 3,
            # EVALUATION.md 8.13 item 4.
            out.append(Document(
                page_content=content,
                metadata={"source": pdf_path, "page": p_start - 1, "page_end": p_end - 1},
            ))
    return out


def build_chunks_pymupdf_md(books_dir: str) -> List[Document]:
    """Markdown ingestion via PyMuPDF4LLM with heading-aware section chunking."""
    import pymupdf4llm

    if not os.path.isdir(books_dir):
        raise RuntimeError(f"Books directory not found: {books_dir}")

    pdf_files = sorted(
        f for f in os.listdir(books_dir) if f.lower().endswith(".pdf")
    )
    if not pdf_files:
        raise RuntimeError(f"No PDF files found in {books_dir}")

    out: List[Document] = []
    for pdf in pdf_files:
        path = os.path.join(books_dir, pdf)
        page_chunks = pymupdf4llm.to_markdown(path, page_chunks=True)
        pages = []
        for pc in page_chunks:
            metadata = pc.get("metadata") or {}
            raw_page = metadata.get("page_number")
            if raw_page is None:
                raw_page = metadata.get("page")
            if raw_page is None:
                raise ValueError(f"{path}: missing physical page metadata")
            try:
                pg = int(raw_page)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}: invalid physical page metadata {raw_page!r}") from exc
            if pg < 1:
                raise ValueError(f"{path}: invalid physical page {raw_page!r}")
            pages.append((pg, pc.get("text", "") or ""))
        out.extend(_chunk_markdown_pages(path, pages))
    return out


def build_chunks_marker(books_dir: str, mode: str = "fast") -> List[Document]:
    """VLM-tier ingestion via Marker 2 (Surya layout models).

    Fixes reading-order collapse and fused-word damage that survives text-layer
    extraction. Requires `pip install marker-pdf`; first call downloads model
    artifacts. Pages recovered from marker's pagination markers.
    """
    from marker.config.parser import ConfigParser
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    if not os.path.isdir(books_dir):
        raise RuntimeError(f"Books directory not found: {books_dir}")

    pdf_files = sorted(
        f for f in os.listdir(books_dir) if f.lower().endswith(".pdf")
    )
    if not pdf_files:
        raise RuntimeError(f"No PDF files found in {books_dir}")

    models = create_model_dict()
    out: List[Document] = []
    for pdf in pdf_files:
        path = os.path.join(books_dir, pdf)
        config_parser = ConfigParser(
            {
                "output_format": "markdown",
                "paginate_output": True,
                "mode": mode,
            }
        )
        converter = PdfConverter(
            config=config_parser.generate_config_dict(),
            artifact_dict=models,
            processor_list=config_parser.get_processors(),
            renderer=config_parser.get_renderer(),
            llm_service=config_parser.get_llm_service(),
        )
        rendered = converter(path)
        md, _ext = text_from_rendered(rendered)
        if not isinstance(md, str):
            md = str(md)

        # Split pagination markers: '\n\n{PAGE_NUMBER}\n\n----------\n\n'
        parts = re.split(r"\n*\s*\{PAGE_NUMBER\}\s*\n*-+\s*\n*", md)
        pages: List[Tuple[int, str]] = []
        for i, seg in enumerate(parts, start=1):
            if seg.strip():
                pages.append((i, seg))
        out.extend(_chunk_markdown_pages(path, pages))
    return out


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def load_chunks() -> List[Document]:
    if os.path.exists(config.chunks_persist_path):
        with open(config.chunks_persist_path, "rb") as handle:
            return pickle.load(handle)

    backend = getattr(config, "ingest_backend", "pypdf")
    builders = {
        "pymupdf_md": build_chunks_pymupdf_md,
        "marker": build_chunks_marker,
        "pypdf": build_chunks,
    }
    builder = builders.get(backend, build_chunks)
    chunks = builder(config.books_dir)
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
    faiss_file = os.path.join(config.faiss_persist_dir, "index.faiss")
    if os.path.exists(config.faiss_persist_dir) and os.path.exists(faiss_file):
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

    def hybrid_search(self, query: str, k: int | None = None) -> List[Document]:
        target_k = k or self.k
        dense_results = self.vector_store.similarity_search_with_score(query, k=target_k)
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_results = self._sparse_ranked(bm25_scores, target_k)
        splade_results = self._splade_ranked(query, target_k) if os.getenv("KSTATE_SPLADE") == "1" else []
        return self._rrf_fusion(dense_results, sparse_results, target_k=target_k,
                                splade_results=splade_results)

    def _splade_ranked(self, query: str, k: int) -> List[int]:
        import numpy as np
        import scipy.sparse as sp
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        if not hasattr(self, "_splade"):
            cache = Path(__file__).resolve().parent / "evaluation" / "results" / "_splade_matrix.npz"
            with np.load(cache) as data:
                signature = hashlib.sha256("".join(get_doc_hash(d) for d in self.chunks).encode()).hexdigest()
                if (str(data["signature"]) != signature or str(data["model"]) != "prithivida/Splade_PP_en_v1"
                    or int(data["max_len"]) != 256 or int(data["top_terms"]) != 512):
                    raise ValueError("SPLADE index does not match the corpus or model")
                matrix = sp.csr_matrix((data["vals"], (data["rows"], data["cols"])),
                                       shape=(len(self.chunks), int(data["vocab"])))
            tokenizer = AutoTokenizer.from_pretrained("prithivida/Splade_PP_en_v1", local_files_only=True)
            model = AutoModelForMaskedLM.from_pretrained("prithivida/Splade_PP_en_v1", local_files_only=True).eval()
            self._splade = tokenizer, model, matrix

        tokenizer, model, matrix = self._splade
        encoded = tokenizer([query], padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**encoded).logits
            vector = (torch.log1p(torch.relu(logits)) * encoded["attention_mask"].unsqueeze(-1)).max(dim=1).values
        scores = np.asarray(matrix @ vector[0].numpy()).ravel()
        count = min(k, len(scores))
        if not count:
            return []
        top = np.argpartition(-scores, count)[:count] if count < len(scores) else np.arange(count)
        return [int(i) for i in top[np.argsort(-scores[top])] if scores[i] > 0]

    def _sparse_ranked(self, bm25_scores, target_k: int) -> List[Tuple[int, float]]:
        """Rank BM25 hits, excluding chunks with no lexical match.

        Without the score>0 filter, a query with few lexical matches has its
        sparse list padded with index-ordered chunks (0, 1, 2 ... = book1 front
        matter, Series Editors, table of contents). Those score 0 yet still
        collect 1/(60+rank+1) in _rrf_fusion, so a front-matter chunk at sparse
        rank 10 (1/71 = 0.0141) can outrank a legitimate dense-only hit at dense
        rank 8 (1/69 = 0.0145), pushing real evidence out of doc_grade_top_n.

        Measured blast radius: 0 of the 50 evaluation questions are affected
        (every one returns 60/60 non-zero BM25 hits), so this is NOT the cause of
        the F2 false abstentions or the Fact R@k insensitivity. It fires only on
        near-zero-overlap queries - gibberish, single OOV tokens, heavy typos -
        where verified: 60/60 padded and 12/12 front matter in the graded top 12.
        Correctness fix for query robustness; not an eval-drift fix.
        """
        scored = [(idx, s) for idx, s in enumerate(bm25_scores) if s > 0.0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:target_k]

    def dense_search(self, query: str, k: int | None = None) -> List[Document]:
        target_k = k or config.top_k
        return self.vector_store.similarity_search(query, k=target_k)

    def sparse_search(self, query: str, k: int | None = None) -> List[Document]:
        target_k = k or config.top_k
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        # Same >0 filter as hybrid_search, so a sparse-only probe is not padded
        # with index-ordered front matter either.
        return [self.chunks[idx] for idx, _score in self._sparse_ranked(bm25_scores, target_k)]

    def _rrf_fusion(
        self,
        dense_results: List[Tuple[Document, float]],
        sparse_results: List[Tuple[int, float]],
        rrf_k: int = 60,
        target_k: int | None = None,
        splade_results: List[int] | None = None,
    ) -> List[Document]:
        scores: Dict[str, float] = {}
        docs_by_id: Dict[str, Document] = {}

        for rank, (doc, _) in enumerate(dense_results):
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            docs_by_id[doc_id] = doc

        # Credit only sparse entries that actually matched. Enforced here as well
        # as in _sparse_ranked because this is where RRF credit is granted, so
        # any future caller passing raw scores cannot reintroduce the padding.
        sparse_rank = 0
        for idx, score in sparse_results:
            if score <= 0.0:
                continue
            doc = self.chunks[idx]
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + sparse_rank + 1)
            sparse_rank += 1
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = doc

        for rank, idx in enumerate(splade_results or []):
            doc = self.chunks[idx]
            doc_id = get_doc_hash(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            docs_by_id.setdefault(doc_id, doc)

        sorted_docs = sorted(
            [(docs_by_id[d_id], scores[d_id]) for d_id in scores.keys()],
            key=lambda x: x[1],
            reverse=True,
        )
        limit = target_k or config.top_k
        return [doc for doc, _ in sorted_docs[:limit]]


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
        """Legacy helper function; multi-turn execution is now native in StateGraph nodes."""
        all_docs = list(initial_docs) if initial_docs else []
        context = "\n\n".join([d.page_content for d in all_docs])
        return {
            "all_docs": all_docs,
            "context": context,
            "turns": 1,
            "evaluation": {"status": "COMPLETE"},
            "subqueries": [question],
        }