
from pathlib import Path
from uuid import UUID

from app.services.local_qdrant_service import delete_document_vectors


UPLOAD_DIRECTORY = Path(__file__).resolve().parents[2] / "uploads"

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def delete_document(document_id: str) -> dict:
    """
    Delete an uploaded document and all associated Qdrant vectors.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID cannot be empty")

    try:
        document_id = str(UUID(document_id.strip()))
    except ValueError as exc:
        raise ValueError("Invalid document ID format") from exc

    matching_files = []

    if UPLOAD_DIRECTORY.exists():
        for extension in ALLOWED_EXTENSIONS:
            file_path = UPLOAD_DIRECTORY / f"{document_id}{extension}"

            if file_path.is_file():
                matching_files.append(file_path)

    # Check vector existence and delete vectors.
    deleted_chunks = delete_document_vectors(document_id)

    # Delete original files.
    deleted_files = 0

    for file_path in matching_files:
        file_path.unlink()
        deleted_files += 1

    deleted = deleted_chunks > 0 or deleted_files > 0

    return {
        "document_id": document_id,
        "deleted_chunks": deleted_chunks,
        "deleted_files": deleted_files,
        "deleted": deleted,
        "message": (
            "Document and associated vectors deleted successfully"
            if deleted
            else "Document not found"
        )
    }
