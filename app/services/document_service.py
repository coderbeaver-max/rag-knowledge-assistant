
from pathlib import Path
from uuid import uuid4
from io import BytesIO

from fastapi import HTTPException, UploadFile
from pypdf import PdfReader


UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


async def process_document(file: UploadFile):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    original_filename = file.filename.replace("\\", "/").split("/")[-1]

    if not original_filename.strip():
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )

    file_content = await file.read(MAX_FILE_SIZE + 1)

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit"
        )

    try:
        if extension == ".pdf":
            reader = PdfReader(BytesIO(file_content))

            if reader.is_encrypted:
                raise HTTPException(
                    status_code=400,
                    detail="Encrypted PDF files are not supported"
                )

            extracted_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            content_type = "application/pdf"

        else:
            try:
                extracted_text = file_content.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="TXT files must use UTF-8 encoding"
                ) from exc

            content_type = "text/plain"

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Unable to extract document text"
        ) from exc

    if not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in the document"
        )

    document_id = str(uuid4())

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    stored_filename = f"{document_id}{extension}"
    file_path = UPLOAD_DIR / stored_filename
    temporary_path = UPLOAD_DIR / f".{stored_filename}.tmp"

    try:
        temporary_path.write_bytes(file_content)
        temporary_path.replace(file_path)

    except OSError as exc:
        temporary_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Unable to store uploaded document"
        ) from exc

    return {
        "document_id": document_id,
        "filename": original_filename,
        "content_type": content_type,
        "size_bytes": len(file_content),
        "extracted_characters": len(extracted_text),
        "extracted_text": extracted_text,
        "message": "Document uploaded and text extracted successfully"
    }
