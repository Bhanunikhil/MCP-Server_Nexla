import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv


@dataclass
class Config:
    # LLM settings (Ollama local server)
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings model - all-MiniLM-L6-v2 is fast and lightweight for local CPU
    embedding_model: str = "all-MiniLM-L6-v2"

    # Paths
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    chroma_persist_dir: Path = field(default_factory=lambda: Path("./chroma_db"))

    # RAG parameters
    top_k: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200


def load_config() -> Config:
    load_dotenv()

    # Fallback to sensible local defaults if env vars aren't present
    return Config(
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        data_dir=Path(os.getenv("DATA_DIR", "./data")),
        chroma_persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")),
        top_k=int(os.getenv("TOP_K", "5")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
    )
