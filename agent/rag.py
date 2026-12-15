"""RAG — load documents, chunk them with structure, index incrementally, and
retrieve with hybrid (vector + keyword) search.

Pipeline:
  1. Load: Markdown is split by its headings, PDFs by page, text files whole.
     Every chunk keeps its source file, section heading path and page.
  2. Index: chunks are embedded into FAISS and scored with BM25. Only files
     that are new or changed since the last ingest are (re)processed.
  3. Retrieve: vector search and BM25 each return candidates, merged with
     Reciprocal Rank Fusion. An optional LLM re-ranker reorders the top ones.
  4. Answer: results are formatted with citations the model can quote.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

logger = logging.getLogger("agent.rag")

_DEFAULT_DOCS_DIR = "docs"
_DEFAULT_INDEX_DIR = os.path.join("data", "rag_index")
SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}
MODES = ("vector", "bm25", "hybrid")
# Bump when chunking logic changes, so existing indexes are rebuilt.
CHUNKER_VERSION = 3
# Pieces shorter than this (e.g. a lone page title) carry no answerable content
# but can still outrank real passages on keyword overlap.
MIN_CHUNK_CHARS = 60
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

Reranker = Callable[[str, list[str]], list[int]]
QueryRewriter = Callable[[str], str]
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


# ---- embeddings ------------------------------------------------------------

class PrefixedEmbeddings(Embeddings):
    """nomic-embed-text is trained with task prefixes; without them, queries and
    documents land in less comparable parts of the vector space."""

    def __init__(self, base: Embeddings, doc_prefix: str, query_prefix: str):
        self.base = base
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(self.query_prefix + text)


def default_embeddings(model: str = "nomic-embed-text", base_url: str | None = None) -> Embeddings:
    kwargs: dict[str, Any] = {"model": model}
    if base_url:
        kwargs["base_url"] = base_url
    base = OllamaEmbeddings(**kwargs)
    if model.startswith("nomic-embed-text"):
        return PrefixedEmbeddings(base, "search_document: ", "search_query: ")
    return base


# ---- keyword search --------------------------------------------------------

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i in is it its "
    "me my no not of on or so that the this to was what when where which who "
    "why will with you your".split()
)
_TOKEN = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens; identifiers like mcp_server also yield their parts.
    Chinese characters become one token each."""
    tokens: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if "_" in tok.strip("_"):
            tokens.extend(part for part in tok.split("_") if part)
    return tokens


class BM25:
    """Okapi BM25: scores documents by query-term frequency, weighted by how
    rare each term is (IDF) and normalized by document length."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.freqs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / len(docs)) if docs else 0.0
        df = Counter(term for d in docs for term in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        result = []
        for freq, length in zip(self.freqs, self.lengths):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            for term in query:
                tf = freq.get(term)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            result.append(score)
        return result


def reciprocal_rank_fusion(rankings: Iterable[list[str]], k: int = 60) -> list[str]:
    """Merge ranked id lists: each list adds 1 / (k + rank) to an id's score."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


# ---- loading and chunking ----------------------------------------------------

def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_chunks(path: Path, source: str, chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Split one file into chunks that know their source, section and page."""
    suffix = path.suffix.lower()
    sections: list[tuple[str, int | None, str]] = []  # (section, page, text)

    if suffix == ".md":
        splitter = MarkdownHeaderTextSplitter(
            [("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
        )
        text = _HTML_COMMENT.sub("", path.read_text(encoding="utf-8"))
        for doc in splitter.split_text(text):
            heading = " > ".join(doc.metadata[k] for k in ("h1", "h2", "h3") if k in doc.metadata)
            sections.append((heading, None, doc.page_content))
    elif suffix == ".pdf":
        for doc in PyPDFLoader(str(path)).load():
            page = int(doc.metadata.get("page", 0)) + 1
            sections.append((f"page {page}", page, doc.page_content))
    else:
        sections.append(("", None, path.read_text(encoding="utf-8", errors="replace")))

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[dict] = []
    for section, page, text in sections:
        for piece in splitter.split_text(text):
            if len(piece.strip()) < MIN_CHUNK_CHARS:
                continue
            chunks.append({
                "id": f"{source}#{len(chunks)}",
                "source": source,
                "section": section,
                "page": page,
                "content": piece,
            })
    return chunks


def _index_text(chunk: dict) -> str:
    """What gets embedded and keyword-scored: the section path adds context
    that a chunk cut from the middle of a section would otherwise lack."""
    return f"{chunk['section']}\n{chunk['content']}" if chunk["section"] else chunk["content"]


def citation(chunk: dict) -> str:
    parts = [chunk["source"]]
    if chunk["section"] and not chunk["page"]:
        parts.append(chunk["section"])
    if chunk["page"]:
        parts.append(f"page {chunk['page']}")
    return " — ".join(parts)


# ---- the store -------------------------------------------------------------

class RAGStore:
    """Document index with incremental updates and hybrid retrieval."""

    def __init__(
        self,
        docs_dir: str = _DEFAULT_DOCS_DIR,
        index_dir: str = _DEFAULT_INDEX_DIR,
        embeddings: Embeddings | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        mode: str = "hybrid",
        top_k: int = 4,
        candidates: int = 20,
        reranker: Reranker | None = None,
        rerank_candidates: int = 10,
        rewriter: QueryRewriter | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.docs_dir = Path(docs_dir)
        self.index_dir = Path(index_dir)
        self.embeddings = embeddings or default_embeddings()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.mode = mode
        self.top_k = top_k
        self.candidates = candidates
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.rewriter = rewriter

        self.vectorstore: FAISS | None = None
        self.chunks: dict[str, dict] = {}
        self.manifest: dict[str, dict] = {}  # source -> {"hash", "ids"}
        self._indexed_settings: dict | None = None
        self._bm25: BM25 | None = None
        self._bm25_ids: list[str] = []

    def _settings(self) -> dict:
        """Chunking settings; an index built with different ones is rebuilt."""
        return {
            "chunker": CHUNKER_VERSION,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }

    # ---- ingest ------------------------------------------------------------

    def ingest(self, rebuild: bool = False, verbose: bool = False) -> dict[str, int]:
        """Index new and changed files under docs_dir; drop deleted ones.

        Returns counts: files, chunks, added, updated, removed, unchanged.
        """
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Documents directory not found: {self.docs_dir.resolve()}")
        files = {
            p.relative_to(self.docs_dir).as_posix(): p
            for p in sorted(self.docs_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            and not any(part.startswith(".") for part in p.parts)
        }
        if not files:
            raise ValueError(f"No supported documents found in {self.docs_dir.resolve()}")
        if rebuild or self._indexed_settings != self._settings():
            self.vectorstore, self.chunks, self.manifest = None, {}, {}

        hashes = {source: _file_hash(path) for source, path in files.items()}
        removed = [s for s in self.manifest if s not in files]
        updated = [s for s in files if s in self.manifest and self.manifest[s]["hash"] != hashes[s]]
        added = [s for s in files if s not in self.manifest]

        stale_ids = [i for s in removed + updated for i in self.manifest[s]["ids"]]
        if stale_ids and self.vectorstore is not None:
            self.vectorstore.delete(stale_ids)
        for chunk_id in stale_ids:
            self.chunks.pop(chunk_id, None)
        for source in removed:
            del self.manifest[source]

        for source in added + updated:
            new_chunks = load_chunks(files[source], source, self.chunk_size, self.chunk_overlap)
            if verbose:
                print(f"  {source}: {len(new_chunks)} chunk(s)")
            self._add(new_chunks)
            self.manifest[source] = {"hash": hashes[source], "ids": [c["id"] for c in new_chunks]}

        self._indexed_settings = self._settings()
        self._rebuild_keyword_index()
        self.save()
        stats = {
            "files": len(files),
            "chunks": len(self.chunks),
            "added": len(added),
            "updated": len(updated),
            "removed": len(removed),
            "unchanged": len(files) - len(added) - len(updated),
        }
        logger.info("RAG ingest: %s", stats)
        return stats

    def _add(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        texts = [_index_text(c) for c in chunks]
        metadatas = [{"id": c["id"]} for c in chunks]
        ids = [c["id"] for c in chunks]
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas, ids=ids)
        else:
            self.vectorstore.add_texts(texts, metadatas=metadatas, ids=ids)
        self.chunks.update({c["id"]: c for c in chunks})

    def _rebuild_keyword_index(self) -> None:
        self._bm25_ids = list(self.chunks)
        self._bm25 = BM25([tokenize(_index_text(self.chunks[i])) for i in self._bm25_ids])

    # ---- retrieval ---------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        mode: str | None = None,
        rerank: bool | None = None,
    ) -> list[dict]:
        """Return the k most relevant chunks for the query."""
        if not self.chunks:
            return []
        mode = mode or self.mode
        k = k or self.top_k
        rerank = (self.reranker is not None) if rerank is None else rerank

        queries = [query]
        if self.rewriter is not None:
            rewritten = self.rewriter(query).strip()
            if rewritten and rewritten != query:
                queries.append(rewritten)

        rankings = []
        for q in queries:
            if mode in ("vector", "hybrid"):
                hits = self.vectorstore.similarity_search_with_score(q, k=self.candidates)
                rankings.append([doc.metadata["id"] for doc, _ in hits])
            if mode in ("bm25", "hybrid"):
                scores = self._bm25.scores(tokenize(q))
                order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
                rankings.append([self._bm25_ids[i] for i in order[: self.candidates] if scores[i] > 0])
        ranked = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings)

        if rerank and self.reranker is not None and len(ranked) > 1:
            head = ranked[: self.rerank_candidates]
            order = self.reranker(query, [self.chunks[i]["content"] for i in head])
            ranked = [head[i] for i in order] + ranked[self.rerank_candidates:]

        return [self.chunks[i] for i in ranked[:k]]

    def search(self, query: str) -> str:
        """Retrieve and format results with citations, for the agent's tool."""
        if not self.chunks:
            return "Knowledge base is empty. Use /ingest to load documents first."
        hits = self.retrieve(query)
        if not hits:
            return "No relevant documents found."
        parts = [f"[{n}] Source: {citation(c)}\n{c['content']}" for n, c in enumerate(hits, 1)]
        return "\n\n".join(parts) + (
            "\n\nAnswer only from these passages and name their source files. "
            "If they don't contain the answer, say so instead of guessing."
        )

    # ---- persistence -------------------------------------------------------

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.vectorstore is not None:
            self.vectorstore.save_local(str(self.index_dir))
        state = {"settings": self._indexed_settings, "manifest": self.manifest, "chunks": self.chunks}
        (self.index_dir / "chunks.json").write_text(
            json.dumps(state, ensure_ascii=False), encoding="utf-8"
        )

    def load(self) -> bool:
        """Load a saved index. Returns False if none exists or it was built with
        different chunking settings; run ingest() in either case."""
        state_path = self.index_dir / "chunks.json"
        if not (state_path.exists() and (self.index_dir / "index.faiss").exists()):
            return False
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("settings") != self._settings():
            return False
        self.manifest, self.chunks = state["manifest"], state["chunks"]
        self._indexed_settings = state.get("settings")
        self.vectorstore = FAISS.load_local(
            str(self.index_dir), self.embeddings, allow_dangerous_deserialization=True
        )
        self._rebuild_keyword_index()
        return True

    # ---- status ------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return bool(self.chunks)

    def status(self) -> str:
        if not self.is_ready:
            return "RAG index: not loaded. Use /ingest to build."
        reranking = "on" if self.reranker else "off"
        return (
            f"RAG index: ready\n"
            f"  Files:      {len(self.manifest)}\n"
            f"  Chunks:     {len(self.chunks)}\n"
            f"  Retrieval:  {self.mode}, top {self.top_k}, re-ranking {reranking}\n"
            f"  Index path: {self.index_dir}/"
        )


# ---- optional LLM helpers --------------------------------------------------

TRANSLATE_PROMPT = (
    "Translate the user's search query into English for searching English "
    "technical documentation. Keep code names, identifiers and numbers unchanged. "
    "Reply with the English query only."
)


def make_llm_translator(model: str = "qwen3:8b") -> QueryRewriter:
    """A query rewriter that translates CJK queries to English with the chat
    model. Queries without CJK characters are returned unchanged, without a call."""
    from .client import OllamaClient

    client = OllamaClient(model=model)

    def translate(query: str) -> str:
        if not _CJK.search(query):
            return query
        try:
            response = client.chat(messages=[
                {"role": "system", "content": TRANSLATE_PROMPT},
                {"role": "user", "content": query},
            ])
        except Exception as exc:  # noqa: BLE001 — fall back to the original query
            logger.warning("Query translation failed: %s", exc)
            return query
        return (response.get("message", response).get("content") or query).strip()

    return translate


# ---- optional LLM re-ranker ------------------------------------------------

RERANK_PROMPT = (
    "You rank search results. Given a question and numbered passages, reply with "
    "the passage numbers ordered from most to least useful for answering the "
    "question, comma-separated, for example: 3,1,2. Reply with numbers only."
)


def make_llm_reranker(model: str = "qwen3:8b") -> Reranker:
    """A re-ranker that asks the local chat model to order the passages.

    Slower than a dedicated cross-encoder, but needs no extra download.
    """
    from .client import OllamaClient

    client = OllamaClient(model=model)

    def rerank(query: str, passages: list[str]) -> list[int]:
        listing = "\n\n".join(f"[{n}] {p[:600]}" for n, p in enumerate(passages, 1))
        response = client.chat(messages=[
            {"role": "system", "content": RERANK_PROMPT},
            {"role": "user", "content": f"Question: {query}\n\nPassages:\n{listing}"},
        ])
        text = (response.get("message", response).get("content") or "")
        order: list[int] = []
        for match in re.findall(r"\d+", text):
            n = int(match) - 1
            if 0 <= n < len(passages) and n not in order:
                order.append(n)
        return order + [n for n in range(len(passages)) if n not in order]

    return rerank
