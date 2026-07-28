"""
Tests for the Nexla MCP Document Q&A Server.
"""

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_config_loads():
    """Test that configuration loads with defaults."""
    from src.config import Config, load_config

    config = load_config()
    assert config.ollama_model == "llama3.2"
    assert config.chunk_size == 1000
    assert config.chunk_overlap == 200
    assert config.top_k == 5


def test_chunk_text_short():
    """Test that short text is returned as a single chunk."""
    from src.ingestion import chunk_text

    text = "This is a short text."
    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long():
    """Test that long text is split into multiple chunks."""
    from src.ingestion import chunk_text

    # Create a text longer than chunk_size
    text = "This is sentence number one. " * 100  # ~2900 chars
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=100)
    assert len(chunks) > 1

    # Verify all original content is represented
    combined = " ".join(chunks)
    assert "sentence number one" in combined


def test_document_chunk_metadata():
    """Test DocumentChunk metadata properties."""
    from src.ingestion import DocumentChunk

    chunk = DocumentChunk(
        text="Sample text",
        doc_name="test_doc",
        page_number=3,
        chunk_index=5,
        total_pages=10,
    )

    assert chunk.chunk_id == "test_doc::page_3::chunk_5"
    assert chunk.source_reference == "test_doc (Page 3/10)"


def test_answer_response_format():
    """Test AnswerResponse formatting."""
    from src.generator import AnswerResponse

    answer = AnswerResponse(
        answer="The answer is 42.",
        sources=[
            {"document": "guide", "page": 7, "relevance_score": 0.95},
        ],
        question="What is the answer?",
    )

    d = answer.to_dict()
    assert d["question"] == "What is the answer?"
    assert d["answer"] == "The answer is 42."
    assert len(d["sources"]) == 1

    readable = answer.format_readable()
    assert "The answer is 42." in readable
    assert "guide (Page 7)" in readable


if __name__ == "__main__":
    test_config_loads()
    test_chunk_text_short()
    test_chunk_text_long()
    test_document_chunk_metadata()
    test_answer_response_format()
    print("All tests passed!")
