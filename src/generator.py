from dataclasses import dataclass
import httpx
from .retriever import SearchResult


@dataclass
class AnswerResponse:
    answer: str
    sources: list[dict]
    question: str

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
        }

    def format_readable(self) -> str:
        parts = [self.answer, "", "**Sources:**"]
        for src in self.sources:
            parts.append(f"  - {src['document']} (Page {src['page']})")
        return "\n".join(parts)


# Strict system prompt enforcing zero external hallucination
RAG_SYSTEM_PROMPT = """You are a document Q&A engine. You answer questions strictly based on the provided context passages.

Guidelines:
1. Rely ONLY on the provided text passages. Do not use outside knowledge.
2. If the context does not contain the answer, explicitly state that the documents do not contain this information.
3. Keep the tone concise and objective.
4. When citing facts, mention the document title and page number as provided in the context headings."""


def _build_context(results: list[SearchResult]) -> str:
    parts = []
    for result in results:
        parts.append(
            f"[Document: {result.doc_name} | Page {result.page_number}]\n"
            f"{result.text}\n"
        )
    return "\n---\n".join(parts)


def _extract_sources(results: list[SearchResult]) -> list[dict]:
    seen = set()
    sources = []
    for result in results:
        key = (result.doc_name, result.page_number)
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "document": result.doc_name,
                    "page": result.page_number,
                    "relevance_score": round(1 - result.distance, 3),
                }
            )
    return sources


async def generate_answer(
    question: str,
    search_results: list[SearchResult],
    ollama_model: str = "llama3.2",
    ollama_base_url: str = "http://localhost:11434",
) -> AnswerResponse:
    if not search_results:
        return AnswerResponse(
            answer="No relevant content found in the ingested documents to answer your question.",
            sources=[],
            question=question,
        )

    context = _build_context(search_results)
    user_prompt = (
        f"Answer the question below using ONLY the provided document context.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}"
    )

    payload = {
        "model": ollama_model,
        "messages": [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,  # Low temp for deterministic RAG outputs
            "num_predict": 1024,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{ollama_base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer_text = data["message"]["content"]
    except httpx.ConnectError:
        raise ConnectionError(f"Ollama server offline at {ollama_base_url}. Start it with `ollama serve`.")
    except httpx.HTTPStatusError as e:
        raise ConnectionError(f"Ollama returned HTTP error {e.response.status_code}. Ensure model '{ollama_model}' is pulled.")

    return AnswerResponse(
        answer=answer_text,
        sources=_extract_sources(search_results),
        question=question,
    )


async def check_ollama_health(ollama_base_url: str = "http://localhost:11434") -> bool:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{ollama_base_url}/api/tags")
            return r.status_code == 200
    except Exception:
        return False
