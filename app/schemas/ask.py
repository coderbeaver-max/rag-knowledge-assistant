
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Question to ask using indexed documents"
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of relevant chunks to retrieve"
    )

    document_id: UUID | None = Field(
        default=None,
        description="Optional document ID to restrict retrieval"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be empty or whitespace")

        return value


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_number: int = Field(..., ge=1)
    document_id: str | None = None
    chunk_id: int | None = None
    filename: str | None = None
    start_index: int | None = Field(default=None, ge=0)
    score: float | None = None


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
