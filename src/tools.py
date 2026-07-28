"""
MCP Tool definitions for the Nexla Document Q&A Server.

Defines three tools:
  - query_documents: Ask natural language questions over indexed PDFs
  - list_documents: List all indexed documents with metadata
  - get_document_summary: Get a summary of a specific document
"""

from .config import Config
from .generator import AnswerResponse, generate_answer
from .retriever import Retriever, SearchResult


async def query_documents(
    question: str,
    retriever: Retriever,
    config: Config,
    document_filter: str | None = None,
) -> dict:
    """
    Answer a natural language question using the indexed PDF documents.

    Performs semantic search over all ingested documents, retrieves the most
    relevant chunks, and generates a grounded answer using the local LLM.

    Args:
        question: Natural language question to answer.
        retriever: The retriever instance for semantic search.
        config: Server configuration.
        document_filter: Optional document name to restrict search to.

    Returns:
        Dictionary with answer, sources, and question.
    """
    # Search for relevant chunks
    search_results = retriever.search(
        query=question,
        top_k=config.top_k,
        doc_name_filter=document_filter,
    )

    # Generate answer with LLM
    answer = await generate_answer(
        question=question,
        search_results=search_results,
        ollama_model=config.ollama_model,
        ollama_base_url=config.ollama_base_url,
    )

    return answer.to_dict()


def list_documents(retriever: Retriever) -> dict:
    """
    List all indexed documents with metadata.

    Returns:
        Dictionary with list of documents and their chunk counts.
    """
    docs = retriever.get_indexed_documents()

    return {
        "total_documents": len(docs),
        "total_chunks": retriever.document_count,
        "documents": docs,
    }


async def get_document_summary(
    document_name: str,
    retriever: Retriever,
    config: Config,
) -> dict:
    """
    Generate a summary of a specific document.

    Retrieves key chunks from the document and asks the LLM to summarize.

    Args:
        document_name: Name of the document to summarize (without extension).
        retriever: The retriever instance.
        config: Server configuration.

    Returns:
        Dictionary with the document summary and metadata.
    """
    # Get chunks from the specific document
    search_results = retriever.search(
        query="What is this document about? Give a comprehensive overview.",
        top_k=8,
        doc_name_filter=document_name,
    )

    if not search_results:
        return {
            "error": f"Document '{document_name}' not found in the index.",
            "available_documents": [
                d["doc_name"] for d in retriever.get_indexed_documents()
            ],
        }

    answer = await generate_answer(
        question=f"Provide a comprehensive summary of the document '{document_name}'. "
        "Cover the main topics, key findings, and important details.",
        search_results=search_results,
        ollama_model=config.ollama_model,
        ollama_base_url=config.ollama_base_url,
    )

    return {
        "document_name": document_name,
        "summary": answer.answer,
        "pages_referenced": list({s["page"] for s in answer.sources}),
    }
