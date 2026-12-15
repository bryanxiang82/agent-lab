from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from agent.rag import BM25, RAGStore, citation, load_chunks, reciprocal_rank_fusion, tokenize

GUIDE = """# Guide

## Setup

Install the package with pip.

```
# Before (v1)
old_setup()
```

## Advanced

### Widgets

Call frobnicate_widget to reset a widget.
"""


def write(root: Path, name: str, text: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def docs(tmp_path) -> Path:
    root = tmp_path / "docs"
    write(root, "guide.md", GUIDE)
    write(root, "notes/readme.txt", "Agent Lab uses nomic-embed-text for embeddings.")
    return root


def make_store(docs: Path, tmp_path: Path, **kwargs) -> RAGStore:
    return RAGStore(
        docs_dir=str(docs),
        index_dir=str(tmp_path / "index"),
        embeddings=DeterministicFakeEmbedding(size=32),
        **kwargs,
    )


def test_tokenize_splits_identifiers_and_drops_stopwords():
    assert tokenize("What is ctx.mcp_server?") == ["ctx", "mcp_server", "mcp", "server"]
    assert tokenize("默认名称") == ["默", "认", "名", "称"]


def test_bm25_prefers_rare_matching_terms():
    docs = [tokenize(t) for t in ["the server starts", "the client starts", "frobnicate the server"]]
    scores = BM25(docs).scores(tokenize("frobnicate server"))

    assert scores.index(max(scores)) == 2
    assert BM25(docs).scores(tokenize("unrelated"))[0] == 0.0


def test_rrf_rewards_agreement_between_rankings():
    merged = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])
    assert merged[0] == "b"


def test_markdown_chunks_keep_heading_path_and_ignore_code_comments(docs):
    chunks = load_chunks(docs / "guide.md", "guide.md", chunk_size=800, chunk_overlap=0)
    sections = [c["section"] for c in chunks]

    # Headings with no text of their own fold into the next section.
    assert sections == ["Guide > Setup", "Guide > Advanced > Widgets"]
    assert "# Before (v1)" in chunks[0]["content"]
    assert [c["id"] for c in chunks] == ["guide.md#0", "guide.md#1"]
    assert citation(chunks[1]) == "guide.md — Guide > Advanced > Widgets"


def test_incremental_ingest_tracks_added_updated_removed(docs, tmp_path):
    store = make_store(docs, tmp_path)

    first = store.ingest()
    assert (first["files"], first["added"]) == (2, 2)
    assert store.ingest()["unchanged"] == 2

    write(docs, "notes/readme.txt", "Now it uses a different embedding model.")
    write(docs, "extra.md", "# Extra\n\nMore text.")
    second = store.ingest()
    assert (second["added"], second["updated"], second["unchanged"]) == (1, 1, 1)
    assert "nomic" not in " ".join(c["content"] for c in store.chunks.values())

    (docs / "extra.md").unlink()
    third = store.ingest()
    assert third["removed"] == 1
    assert not any(c["source"] == "extra.md" for c in store.chunks.values())
    assert len(store.vectorstore.index_to_docstore_id) == len(store.chunks)


def test_comments_and_tiny_chunks_are_dropped(docs):
    path = write(docs, "titled.md", "<!-- attribution -->\nShort title\n\n# Real\n\n" + "Body text. " * 10)
    chunks = load_chunks(path, "titled.md", chunk_size=800, chunk_overlap=0)

    assert len(chunks) == 1
    assert "attribution" not in chunks[0]["content"]


def test_changed_chunk_settings_trigger_rebuild(docs, tmp_path):
    make_store(docs, tmp_path).ingest()

    store = make_store(docs, tmp_path, chunk_size=300)
    store.load()
    stats = store.ingest()

    assert stats["added"] == 2 and stats["unchanged"] == 0
    same_settings = make_store(docs, tmp_path, chunk_size=300)
    same_settings.load()
    assert same_settings.ingest()["unchanged"] == 2


def test_bm25_mode_finds_exact_identifier(docs, tmp_path):
    store = make_store(docs, tmp_path)
    store.ingest()

    top = store.retrieve("frobnicate_widget", k=1, mode="bm25")[0]
    assert top["section"] == "Guide > Advanced > Widgets"


def test_search_output_has_citations(docs, tmp_path):
    store = make_store(docs, tmp_path, mode="bm25")
    store.ingest()

    output = store.search("frobnicate_widget")

    assert output.startswith("[1] Source: guide.md — Guide > Advanced > Widgets\n")
    assert "name their source files" in output
    assert "instead of guessing" in output


def test_reranker_reorders_the_top_candidates(docs, tmp_path):
    seen = []

    def reverse(query, passages):
        seen.append(len(passages))
        return list(reversed(range(len(passages))))

    store = make_store(docs, tmp_path, mode="bm25", reranker=reverse)
    store.ingest()

    plain = store.retrieve("widget setup pip", rerank=False)
    reranked = store.retrieve("widget setup pip")

    assert seen and reranked[0] == plain[len(plain) - 1]


def test_rewriter_adds_a_second_query(docs, tmp_path):
    calls = []

    def to_english(query):
        calls.append(query)
        return "frobnicate_widget" if query == "重置小部件" else query

    store = make_store(docs, tmp_path, mode="bm25", rewriter=to_english)
    store.ingest()

    assert store.retrieve("重置小部件", k=1)[0]["section"] == "Guide > Advanced > Widgets"
    assert calls == ["重置小部件"]


def test_index_survives_reload(docs, tmp_path):
    make_store(docs, tmp_path).ingest()

    reloaded = make_store(docs, tmp_path)
    assert reloaded.load() is True
    assert reloaded.retrieve("frobnicate_widget", k=1, mode="bm25")[0]["source"] == "guide.md"
    assert reloaded.ingest()["unchanged"] == 2


def test_empty_store_and_missing_docs(tmp_path):
    store = make_store(tmp_path / "missing", tmp_path)
    assert store.search("anything").startswith("Knowledge base is empty")
    assert store.load() is False
    with pytest.raises(FileNotFoundError):
        store.ingest()
