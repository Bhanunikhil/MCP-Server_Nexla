"""
Interactive Q&A CLI for the Nexla MCP Document Server.

Run this script to ask questions interactively in your terminal.

Usage:
    python ask.py
"""

import asyncio
import json
import sys
from pathlib import Path

from src.config import load_config
from src.generator import check_ollama_health, generate_answer
from src.retriever import Retriever


async def main():
    config = load_config()

    print("=" * 60)
    print("Nexla MCP Document Q&A Console")
    print("=" * 60)

    if not await check_ollama_health(config.ollama_base_url):
        print(f"Error: Cannot connect to Ollama at {config.ollama_base_url}.")
        print("Please start Ollama using: ollama serve")
        return

    print(f"Loading vector index from '{config.chroma_persist_dir}'...")
    retriever = Retriever(
        embedding_model=config.embedding_model,
        persist_dir=config.chroma_persist_dir,
    )
    print(f"Index loaded: {retriever.document_count} chunks from {len(retriever.get_indexed_documents())} documents.")
    print("=" * 60)
    print("Type your question below (or type 'exit' to quit):\n")

    while True:
        try:
            question = input("\nQuestion: ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit", "q"):
                print("Exiting.")
                break

            print("\nSearching documents and generating answer...")

            search_results = retriever.search(query=question, top_k=config.top_k)
            response = await generate_answer(
                question=question,
                search_results=search_results,
                ollama_model=config.ollama_model,
                ollama_base_url=config.ollama_base_url,
            )

            print("\nAnswer:")
            print("-" * 50)
            print(response.answer)
            print("-" * 50)
            print("\nSources:")
            for src in response.sources:
                print(f"  * Document: {src['document']} (Page {src['page']}, Score: {src['relevance_score']})")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    asyncio.run(main())
