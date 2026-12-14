
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    filename: str
    content_type: str
    size_bytes: int = Field(..., ge=0)
    extracted_characters: int = Field(..., ge=0)
    chunk_count: int = Field(..., ge=0)
    stored_chunks: int = Field(..., ge=0)
    message: str


class DocumentDeleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    deleted_vectors: int = Field(..., ge=0)
    deleted_files: int = Field(..., ge=0)
    message: str
