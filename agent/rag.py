"""RAG module — document loading, embedding, FAISS vector store, and retrieval."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

_DEFAULT_DOCS_DIR = "docs"
_DEFAULT_INDEX_DIR = os.path.join("data", "faiss_index")

_LOADER_MAPPING: dict[str, type] = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
}


class RAGStore:
    """Wraps document ingestion, FAISS index management, and similarity search."""

    def __init__(
        self,
        embedding_model: str = "nomic-embed-text",
        ollama_base_url: str | None = None,
        docs_dir: str = _DEFAULT_DOCS_DIR,
        index_dir: str = _DEFAULT_INDEX_DIR,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.docs_dir = docs_dir
        self.index_dir = index_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        embed_kwargs: dict[str, Any] = {"model": embedding_model}
        if ollama_base_url:
            embed_kwargs["base_url"] = ollama_base_url
        self.embeddings = OllamaEmbeddings(**embed_kwargs)

        self.vectorstore: FAISS | None = None
        self._doc_count = 0
        self._chunk_count = 0

    # ---- ingest ------------------------------------------------------------

    def ingest(self, verbose: bool = False) -> tuple[int, int]:
        """Load documents from *docs_dir*, split, embed, and build the index.

        Returns (doc_count, chunk_count).
        """
        docs_path = Path(self.docs_dir)
        if not docs_path.exists():
            raise FileNotFoundError(f"Documents directory not found: {docs_path.resolve()}")

        all_docs = []
        for ext, loader_cls in _LOADER_MAPPING.items():
            glob_pattern = f"**/*{ext}"
            loader = DirectoryLoader(
                str(docs_path),
                glob=glob_pattern,
                loader_cls=loader_cls,
                silent_errors=True,
            )
            loaded = loader.load()
            if verbose and loaded:
                print(f"  Loaded {len(loaded)} document(s) with {ext} loader")
            all_docs.extend(loaded)

        if not all_docs:
            raise ValueError(f"No supported documents found in {docs_path.resolve()}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = splitter.split_documents(all_docs)

        if verbose:
            print(f"  Split into {len(chunks)} chunks (chunk_size={self.chunk_size})")
            print("  Building FAISS index (embedding chunks)...")

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)

        self._doc_count = len(all_docs)
        self._chunk_count = len(chunks)

        self.save()
        if verbose:
            print(f"  Index saved to {self.index_dir}/")

        return self._doc_count, self._chunk_count

    # ---- search ------------------------------------------------------------

    def search(self, query: str, top_k: int = 4) -> str:
        """Return the top-k most relevant chunks as a formatted string."""
        if self.vectorstore is None:
            return "Knowledge base is empty. Use /ingest to load documents first."

        results = self.vectorstore.similarity_search(query, k=top_k)
        if not results:
            return "No relevant documents found."

        parts: list[str] = []
        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source", "unknown")
            parts.append(f"[{i}] (source: {source})\n{doc.page_content}")
        return "\n\n".join(parts)

    # ---- persistence -------------------------------------------------------

    def save(self) -> None:
        if self.vectorstore is None:
            return
        os.makedirs(self.index_dir, exist_ok=True)
        self.vectorstore.save_local(self.index_dir)

    def load(self) -> bool:
        """Try to load a previously saved index. Returns True on success."""
        index_path = Path(self.index_dir)
        if not (index_path / "index.faiss").exists():
            return False
        self.vectorstore = FAISS.load_local(
            str(index_path),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self._chunk_count = len(self.vectorstore.index_to_docstore_id)
        return True

    # ---- status ------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self.vectorstore is not None

    def status(self) -> str:
        if not self.is_ready:
            return "RAG index: not loaded. Use /ingest to build."
        return (
            f"RAG index: ready\n"
            f"  Documents ingested: {self._doc_count}\n"
            f"  Chunks indexed:     {self._chunk_count}\n"
            f"  Index path:         {self.index_dir}/"
        )
