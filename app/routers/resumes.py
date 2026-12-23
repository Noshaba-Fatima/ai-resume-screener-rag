
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.rag.embeddings import EmbeddingGenerator
from app.rag.vector_store import VectorStore
from app.schemas.resume import UploadResponse
from app.services.resume_service import ResumeService

router = APIRouter()

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Upload configuration
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
PDF_MAGIC_BYTES = b"%PDF-"
PDF_HEADER_CHECK_SIZE = 1024

embedding_model = EmbeddingGenerator()

vector_store = VectorStore(
    embedding_dimension=384,
)

resume_service = ResumeService(
    embedding_model=embedding_model,
    vector_store=vector_store,
)


def validate_pdf(file_bytes: bytes) -> None:
    """
    Validate that uploaded bytes have a PDF signature
    and can be parsed as a PDF document.

    Raises HTTPException if validation fails.
    """

    # Reject empty files.
    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    # Reject oversized files.
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit.",
        )

    # Check the PDF signature rather than trusting the extension.
    # The PDF header may appear within the first 1024 bytes.
    header = file_bytes[:PDF_HEADER_CHECK_SIZE]

    if PDF_MAGIC_BYTES not in header:
        raise HTTPException(
            status_code=400,
            detail="Invalid file: the uploaded content is not a PDF.",
        )

    # Check whether the file can actually be parsed.
    try:
        reader = PdfReader(
            __import__("io").BytesIO(file_bytes),
            strict=True,
        )

        if reader.is_encrypted:
            raise HTTPException(
                status_code=400,
                detail="Password-protected PDFs are not supported.",
            )

        # Accessing the page tree helps detect malformed PDFs.
        if len(reader.pages) == 0:
            raise HTTPException(
                status_code=400,
                detail="The PDF contains no pages.",
            )

    except HTTPException:
        raise

    except (PdfReadError, ValueError, TypeError, KeyError, IndexError):
        raise HTTPException(
            status_code=400,
            detail="The PDF is corrupted or invalid.",
        )


@router.post(
    "/upload",
    response_model=UploadResponse,
)
async def upload_resume(
    file: UploadFile = File(...),
):
    """
    Upload and index a resume after validating its PDF content.
    """

    file_path = None

    try:
        # Read the uploaded content.
        # The size check also applies if the filename has no .pdf extension.
        file_bytes = await file.read(MAX_FILE_SIZE + 1)

        # Validate actual content, not the filename extension.
        validate_pdf(file_bytes)

        # Generate a unique server-side filename.
        # Never use an untrusted filename directly as a filesystem path.
        stored_filename = f"{uuid4().hex}.pdf"
        file_path = UPLOAD_DIR / stored_filename

        # Persist only after validation succeeds.
        file_path.write_bytes(file_bytes)

        # Pass the saved PDF to your existing resume-processing pipeline.
        message = resume_service.upload_resume(str(file_path))

        return UploadResponse(
            message=message,
            filename=file.filename or stored_filename,
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Resume upload or processing failed.")

        # Avoid leaving failed uploads on disk.
        if file_path is not None:
            file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Resume processing failed. Please try again.",
        ) from None

    finally:
        await file.close()
