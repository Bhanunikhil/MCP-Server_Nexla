from dataclasses import dataclass, field
from pathlib import Path
import re
import pymupdf


@dataclass
class DocumentChunk:
    text: str
    doc_name: str
    page_number: int
    chunk_index: int
    total_pages: int

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_name}::page_{self.page_number}::chunk_{self.chunk_index}"

    @property
    def source_reference(self) -> str:
        return f"{self.doc_name} (Page {self.page_number}/{self.total_pages})"


@dataclass
class NexsetMetadataProfile:
    """
    Nexset-inspired Metadata Profile.
    
    Mirrors Nexla's active metadata philosophy by automatically inferring
    structural attributes, topic tags, entity types, and schema properties
    from unstructured document streams.
    """
    doc_name: str
    total_pages: int
    total_chunks: int
    total_words: int
    estimated_read_time_min: float
    detected_headings: list[str] = field(default_factory=list)
    topic_tags: list[str] = field(default_factory=list)
    governance_classification: str = "Internal Enterprise Document"

    def to_dict(self) -> dict:
        return {
            "nexset_id": f"nexset::{self.doc_name}",
            "document_name": self.doc_name,
            "total_pages": self.total_pages,
            "total_chunks": self.total_chunks,
            "total_words": self.total_words,
            "estimated_read_time_min": round(self.estimated_read_time_min, 1),
            "detected_headings": self.detected_headings[:10],  # Top headings
            "topic_tags": self.topic_tags,
            "governance_classification": self.governance_classification,
        }


def extract_text_from_pdf(pdf_path: Path) -> tuple[list[tuple[int, str]], list[str]]:
    doc = pymupdf.open(str(pdf_path))
    pages = []
    headings = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()
        if text:
            pages.append((page_num + 1, text))
            
            # Simple heuristic for heading detection (short lines ending without period or capitalized)
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            for line in lines[:3]:  # Top 3 lines per page
                if 5 <= len(line) <= 60 and not line.endswith(".") and line.isupper() or line.istitle():
                    if line not in headings:
                        headings.append(line)

    doc.close()
    return pages, headings


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            search_start = max(end - 100, start)
            last_period = text.rfind(". ", search_start, end)
            last_newline = text.rfind("\n", search_start, end)

            boundary = max(last_period, last_newline)
            if boundary > start:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - chunk_overlap
        if start <= 0 or (chunks and start <= len(chunks[-1])):
            start = end

    return chunks


def infer_topic_tags(doc_name: str, sample_text: str) -> list[str]:
    tags = set()
    lowered = (doc_name + " " + sample_text).lower()

    if any(k in lowered for k in ["financial", "report", "revenue", "budget", "fiscal", "agency"]):
        tags.add("Financial & Accounting")
    if any(k in lowered for k in ["terrorism", "security", "threat", "defense", "risk"]):
        tags.add("Security & Intelligence")
    if any(k in lowered for k in ["accessible", "eds", "data", "strategy", "geospatial"]):
        tags.add("Data Strategy & Systems")
    if any(k in lowered for k in ["asia", "public", "jrs", "regional", "report"]):
        tags.add("Regional & Policy Analysis")

    if not tags:
        tags.add("General Unstructured Document")

    return sorted(list(tags))


def ingest_pdf(pdf_path: Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> tuple[list[DocumentChunk], NexsetMetadataProfile]:
    doc_name = pdf_path.stem
    pages, headings = extract_text_from_pdf(pdf_path)
    total_pages = len(pages)
    all_chunks = []
    chunk_index = 0
    total_words = 0
    full_sample_text = ""

    for page_number, page_text in pages:
        words = len(page_text.split())
        total_words += words
        if len(full_sample_text) < 3000:
            full_sample_text += " " + page_text

        text_chunks = chunk_text(page_text, chunk_size, chunk_overlap)
        for text in text_chunks:
            all_chunks.append(
                DocumentChunk(
                    text=text,
                    doc_name=doc_name,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    total_pages=total_pages,
                )
            )
            chunk_index += 1

    profile = NexsetMetadataProfile(
        doc_name=doc_name,
        total_pages=total_pages,
        total_chunks=len(all_chunks),
        total_words=total_words,
        estimated_read_time_min=total_words / 200.0,
        detected_headings=headings,
        topic_tags=infer_topic_tags(doc_name, full_sample_text),
    )

    return all_chunks, profile


def ingest_all_pdfs(data_dir: Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> tuple[list[DocumentChunk], dict[str, NexsetMetadataProfile]]:
    pdf_files = sorted(data_dir.glob("**/*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    all_chunks = []
    profiles = {}

    print(f"Ingesting {len(pdf_files)} PDF files with metadata profiling...")
    for pdf_path in pdf_files:
        print(f"  Processing {pdf_path.name}...")
        chunks, profile = ingest_pdf(pdf_path, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)
        profiles[pdf_path.stem] = profile
        print(f"    -> {len(chunks)} chunks, {profile.total_words} words, tags: {profile.topic_tags}")

    print(f"Total: {len(all_chunks)} chunks across {len(pdf_files)} documents")
    return all_chunks, profiles
