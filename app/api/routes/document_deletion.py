
import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.services.document_deletion_service import delete_document


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.delete("/{document_id}")
def delete_document_endpoint(document_id: str):
    try:
        try:
            normalized_id = str(UUID(document_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(
                status_code=422,
                detail="Invalid document ID. A valid UUID is required."
            ) from exc

        result = delete_document(normalized_id)

        if not result["deleted"]:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        return result

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to delete document %s",
            document_id
        )

        raise HTTPException(
            status_code=503,
            detail="Document deletion failed. Please try again."
        ) from exc
