"""Document management routes: upload, list, delete."""
from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from app.config import get_settings
from app.models.schemas import DocMeta, UploadResult
from app.rag.chunker import chunk_documents
from app.rag.loader import load_pdf
from app.rag.vectordb import delete_by_source, list_documents, replace_documents

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def safe_name(filename: str) -> str:
    """The file name without any folder, for both / and \\ on every system."""
    name = re.split(r"[/\\]", filename)[-1].strip()
    if name in ("", ".", "..") or re.search(r'[\x00-\x1f:*?"<>|]', name):
        raise ValueError("This file name cannot be used.")
    return name


# Plain functions: FastAPI runs them in a thread, so reading a long PDF does
# not stop the answers that are being streamed to others.
@router.post("/upload", response_model=list[UploadResult])
def upload(files: list[UploadFile]):
    return [_index(file) for file in files]


def _index(file: UploadFile) -> UploadResult:
    settings = get_settings()
    source = file.filename or ""

    def failed(detail: str) -> UploadResult:
        return UploadResult(source=source, chunks=0, status="error", detail=detail)

    try:
        source = safe_name(source)
    except ValueError as error:
        return failed(str(error))
    if not source.lower().endswith(".pdf"):
        return failed("Only PDF files can be added.")

    limit = settings.max_upload_mb * 1024 * 1024
    content = file.file.read(limit + 1)
    if len(content) > limit:
        return failed(f"The file is larger than {settings.max_upload_mb} MB.")

    # Read it from a temporary folder first: a broken file must not replace a good one.
    with tempfile.TemporaryDirectory(dir=settings.upload_path) as folder:
        path = Path(folder) / source
        path.write_bytes(content)
        try:
            chunks = chunk_documents(load_pdf(path))
        except Exception:  # noqa: BLE001 - PyMuPDF raises many types
            return failed("This PDF could not be read. It may be damaged or have a password.")
        if not chunks:
            return failed("There is no text in this PDF. It may be a scan.")
        try:
            added = replace_documents(source, chunks)
        except Exception:  # noqa: BLE001 - every provider raises its own types
            logger.exception("Indexing %s failed", source)
            return failed("The PDF could not be indexed. Check the OpenAI key and the server log.")
        path.replace(settings.upload_path / source)
    return UploadResult(source=source, chunks=added, status="ok")


@router.get("/documents", response_model=list[DocMeta])
def list_docs():
    return list_documents()


@router.delete("/documents/{source}")
def delete_doc(source: str):
    try:
        if safe_name(source) != source:
            raise ValueError("This file name cannot be used.")
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    delete_by_source(source)
    (get_settings().upload_path / source).unlink(missing_ok=True)
    return {"status": "deleted", "source": source}
