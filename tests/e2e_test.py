"""
End-to-end test script: ingests PDFs, indexes them, and runs sample queries.
Outputs results for the interaction_log.md.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.ingestion import ingest_all_pdfs
from src.retriever import Retriever
from src.generator import generate_answer, check_ollama_health


async def main():
    config = load_config()

    # 1. Check Ollama
    print("=" * 60)
    print("STEP 1: Checking Ollama connectivity...")
    healthy = await check_ollama_health(config.ollama_base_url)
    if not healthy:
        print("ERROR: Ollama is not running. Start it with: ollama serve")
        return
    print("Ollama is running!")

    # 2. Ingest documents
    print("\n" + "=" * 60)
    print("STEP 2: Ingesting PDF documents...")
    chunks, profiles = ingest_all_pdfs(
        data_dir=config.data_dir,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    # 3. Index documents
    print("\n" + "=" * 60)
    print("STEP 3: Indexing documents in ChromaDB...")
    retriever = Retriever(
        embedding_model=config.embedding_model,
        persist_dir=config.chroma_persist_dir,
    )
    retriever.index_chunks(chunks)

    # 4. List documents
    print("\n" + "=" * 60)
    print("STEP 4: Listing indexed documents...")
    docs = retriever.get_indexed_documents()
    list_result = {
        "total_documents": len(docs),
        "total_chunks": retriever.document_count,
        "documents": docs,
    }
    print(json.dumps(list_result, indent=2))

    # 5. Run sample queries
    questions = [
        "What are the main topics covered across all documents?",
        "What government agencies or organizations are discussed in these documents?",
        "What specific security threats or concerns are mentioned in the documents?",
    ]

    print("\n" + "=" * 60)
    print("STEP 5: Running sample queries...")

    results = []
    for i, question in enumerate(questions, 1):
        print(f"\n--- Query {i} ---")
        print(f"Q: {question}")

        search_results = retriever.search(query=question, top_k=config.top_k)
        answer = await generate_answer(
            question=question,
            search_results=search_results,
            ollama_model=config.ollama_model,
            ollama_base_url=config.ollama_base_url,
        )

        result = answer.to_dict()
        results.append(result)
        print(f"A: {result['answer'][:300]}...")
        print(f"Sources: {json.dumps(result['sources'], indent=2)}")

    # 6. Save results
    print("\n" + "=" * 60)
    print("STEP 6: Saving results...")
    with open("e2e_results.json", "w", encoding="utf-8") as f:
        json.dump({"list_documents": list_result, "queries": results}, f, indent=2)
    print("Results saved to e2e_results.json")
    print("\nDONE! All steps completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())
