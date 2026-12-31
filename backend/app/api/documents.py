from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from qdrant_client import QdrantClient

from app.api.deps import Ingest, get_ingest, get_qdrant
from app.core.config import Settings, get_settings
from app.core.security import require_role
from app.core.users import User
from app.rag.ingest import IngestResult
from app.rag.qdrant_store import DocumentSummary, list_documents

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
NOT_PDF = "Only PDF files can be uploaded"

router = APIRouter(prefix="/documents", tags=["documents"])

Admin = Annotated[User, Depends(require_role("admin"))]


@router.post("", status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile,
    _: Admin,
    ingest: Annotated[Ingest, Depends(get_ingest)],
) -> IngestResult:
    # Order: name, size, then content, so nothing is parsed before the cheap checks pass.
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=NOT_PDF)
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, detail="File is larger than 5 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=NOT_PDF)
    try:
        return ingest(data)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("")
def get_documents(
    _: Admin,
    qdrant: Annotated[QdrantClient, Depends(get_qdrant)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[DocumentSummary]:
    return list_documents(qdrant, settings.collection)
