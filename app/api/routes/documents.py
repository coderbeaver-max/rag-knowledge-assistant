
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.document import DocumentUploadResponse
from app.services.document_service import process_document
from app.services.chunking_service import chunk_document
from app.services.local_qdrant_service import store_local_chunks
from app.services.document_deletion_service import delete_document


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse
)
async def upload_document(file: UploadFile = File(...)):
    document = None
    indexing_completed = False

    try:
        # 1. Upload document and extract text.
        document = await process_document(file)

        document_id = document["document_id"]

        # 2. Generate document chunks.
        chunks = chunk_document(
            text=document["extracted_text"],
            metadata={
                "document_id": document_id,
                "filename": document["filename"],
                "content_type": document["content_type"]
            }
        )

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No document chunks were generated"
            )

        # 3. Generate local embeddings and store in Qdrant.
        stored_count = store_local_chunks(chunks)

        # 4. Verify complete indexing.
        if stored_count != len(chunks):
            raise RuntimeError(
                "Document indexing was incomplete"
            )

        indexing_completed = True

        # 5. Return information matching DocumentUploadResponse.
        return {
            "document_id": document_id,
            "filename": document["filename"],
            "content_type": document["content_type"],
            "size_bytes": document["size_bytes"],
            "extracted_characters": document["extracted_characters"],
            "chunk_count": len(chunks),
            "stored_chunks": stored_count,
            "message": (
                "Document uploaded, chunked, locally embedded "
                "and stored successfully"
            )
        }

    except HTTPException:
        if document and not indexing_completed:
            try:
                delete_document(document["document_id"])
            except Exception:
                logger.exception(
                    "Upload cleanup failed for document %s",
                    document["document_id"]
                )
        raise

    except Exception as exc:
        if document and not indexing_completed:
            try:
                delete_document(document["document_id"])
            except Exception:
                logger.exception(
                    "Upload cleanup failed for document %s",
                    document["document_id"]
                )

        logger.exception("Document upload and indexing failed")

        raise HTTPException(
            status_code=500,
            detail="Document processing or indexing failed"
        ) from exc

    finally:
        await file.close()
