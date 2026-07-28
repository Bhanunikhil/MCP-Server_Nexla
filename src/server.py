import json
from typing import Annotated
from fastmcp import FastMCP

from .config import Config, load_config
from .generator import generate_answer
from .ingestion import ingest_all_pdfs
from .retriever import Retriever

mcp = FastMCP(
    name="Nexla Document Intelligence Server",
    instructions=(
        "Nexla-inspired Metadata-Driven MCP server providing document intelligence. "
        "Use `query_documents` to answer questions with grounded source attribution. "
        "Use `list_documents` to view ingested files. "
        "Use `get_nexset_schema` to inspect the auto-generated metadata profile for a document."
    ),
)

_config: Config | None = None
_retriever: Retriever | None = None
_profiles: dict = {}


def _get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def _get_retriever() -> Retriever:
    global _retriever, _profiles
    if _retriever is None:
        config = _get_config()
        _retriever = Retriever(
            embedding_model=config.embedding_model,
            persist_dir=config.chroma_persist_dir,
        )

        # Ingest and generate Nexset profiles
        chunks, profiles = ingest_all_pdfs(
            data_dir=config.data_dir,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        _profiles = profiles

        if not _retriever.is_indexed:
            print("ChromaDB index is empty. Indexing chunks...")
            _retriever.index_chunks(chunks)
        else:
            print(f"Loaded existing index with {_retriever.document_count} chunks.")

    return _retriever


@mcp.tool()
async def query_documents(
    question: Annotated[str, "Natural language question to query against document collection."],
    document_filter: Annotated[str | None, "Optional PDF document name to restrict search."] = None,
) -> str:
    """
    Search indexed PDFs and return a grounded answer with source attribution.
    """
    config = _get_config()
    retriever = _get_retriever()

    search_results = retriever.search(
        query=question,
        top_k=config.top_k,
        doc_name_filter=document_filter,
    )

    answer = await generate_answer(
        question=question,
        search_results=search_results,
        ollama_model=config.ollama_model,
        ollama_base_url=config.ollama_base_url,
    )

    return json.dumps(answer.to_dict(), indent=2)


@mcp.tool()
async def list_documents() -> str:
    """List all ingested PDF documents, chunk counts, and metadata summary."""
    retriever = _get_retriever()
    docs = retriever.get_indexed_documents()

    return json.dumps(
        {
            "total_documents": len(docs),
            "total_chunks": retriever.document_count,
            "documents": docs,
        },
        indent=2,
    )


@mcp.tool()
async def get_nexset_schema(
    document_name: Annotated[str, "Name of the document (without .pdf extension) to inspect metadata schema."],
) -> str:
    """
    Inspect the auto-generated Nexset Metadata Profile for a document.

    Returns inferenced topic tags, word count, estimated reading time, heading hierarchy,
    and governance classification (Nexla Metadata-Driven Design Pattern).
    """
    retriever = _get_retriever()

    if document_name in _profiles:
        profile = _profiles[document_name]
        return json.dumps(profile.to_dict(), indent=2)

    # Fallback if profile not in memory
    docs = retriever.get_indexed_documents()
    matched = [d for d in docs if d["doc_name"] == document_name]
    if matched:
        return json.dumps(
            {
                "nexset_id": f"nexset::{document_name}",
                "document_name": document_name,
                "total_pages": matched[0]["total_pages"],
                "total_chunks": matched[0]["chunk_count"],
                "governance_classification": "Internal Enterprise Document",
            },
            indent=2,
        )

    return json.dumps({"error": f"Document '{document_name}' not found in Nexset registry."}, indent=2)


@mcp.tool()
async def get_document_summary(
    document_name: Annotated[str, "Name of document to summarize (without .pdf extension)."],
) -> str:
    """Summarize a specific PDF document based on retrieved key passages."""
    config = _get_config()
    retriever = _get_retriever()

    search_results = retriever.search(
        query="Provide a full summary and key findings of this document.",
        top_k=8,
        doc_name_filter=document_name,
    )

    if not search_results:
        return json.dumps({"error": f"Document '{document_name}' not found."}, indent=2)

    answer = await generate_answer(
        question=f"Summarize the main topics and key details of document '{document_name}'.",
        search_results=search_results,
        ollama_model=config.ollama_model,
        ollama_base_url=config.ollama_base_url,
    )

    return json.dumps(
        {
            "document_name": document_name,
            "summary": answer.answer,
            "pages_referenced": sorted({s["page"] for s in answer.sources}),
        },
        indent=2,
    )


@mcp.tool()
async def reingest_documents() -> str:
    """Re-scan the data directory and update the ChromaDB vector index."""
    global _retriever, _profiles
    config = _get_config()

    _retriever = Retriever(
        embedding_model=config.embedding_model,
        persist_dir=config.chroma_persist_dir,
    )

    chunks, profiles = ingest_all_pdfs(
        data_dir=config.data_dir,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    _profiles = profiles

    new_count = _retriever.index_chunks(chunks)

    return json.dumps(
        {
            "status": "success",
            "new_chunks_indexed": new_count,
            "total_chunks": _retriever.document_count,
        },
        indent=2,
    )


def main():
    mcp.run()


if __name__ == "__main__":
    main()
