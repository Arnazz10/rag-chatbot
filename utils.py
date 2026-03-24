from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from fastapi import UploadFile
from langchain.schema import Document


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create required directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def is_pdf_file(filename: str, content_type: str | None) -> bool:
    """Validate a file as PDF using both extension and MIME type when available."""
    has_pdf_extension = filename.lower().endswith(".pdf")
    return has_pdf_extension and (content_type in {None, "", "application/pdf"} or "pdf" in content_type.lower())


async def save_upload_file(file: UploadFile, upload_dir: Path) -> Path:
    """Persist an uploaded PDF to disk using a sanitized file name."""
    safe_name = sanitize_filename(file.filename or "document.pdf")
    destination = upload_dir / safe_name

    data = await file.read()
    if not data:
        raise ValueError("Uploaded file is empty.")

    destination.write_bytes(data)
    await file.close()
    return destination


def sanitize_filename(filename: str) -> str:
    """Strip unsafe characters from uploaded file names while preserving readability."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    return cleaned or "document.pdf"


def deduplicate_sources(documents: list[Document]) -> list[str]:
    """Return unique source file names in original retrieval order."""
    seen: set[str] = set()
    sources: list[str] = []
    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        if source not in seen:
            seen.add(source)
            sources.append(source)
    return sources


def build_source_snippets(documents: list[Document], snippet_length: int = 220) -> list[str]:
    """Create short source snippets for UI display and debugging."""
    snippets: list[str] = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_label = f"page {page + 1}" if isinstance(page, int) else "page ?"
        text = " ".join(doc.page_content.split())
        snippet = text[:snippet_length].rstrip()
        if len(text) > snippet_length:
            snippet += "..."
        snippets.append(f"{source} ({page_label}): {snippet}")
    return snippets
