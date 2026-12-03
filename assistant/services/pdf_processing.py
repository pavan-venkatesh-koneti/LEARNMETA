from dataclasses import dataclass
import logging

from django.db import DatabaseError, transaction
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

from materials.models import DocumentChunk

from .embeddings import DOCUMENT_TASK_TYPE, embed_texts
from .gemini import GeminiServiceError

logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """A safe PDF extraction, chunking, or indexing error."""


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: int
    document_name: str
    page_number: int
    text: str
    score: float
    chunk_index: int = 0
    embedding: list[float] | None = None


def extract_document_chunks(
    document,
    words_per_chunk: int = 220,
    overlap_words: int = 40,
) -> list[RetrievedChunk]:
    if words_per_chunk <= 0 or overlap_words < 0 or overlap_words >= words_per_chunk:
        raise ValueError('Chunk overlap must be non-negative and smaller than chunk size.')

    try:
        with document.file.open('rb') as pdf_file:
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                raise DocumentProcessingError(
                    f'{document.title} is password-protected and cannot be read.'
                )
            chunks = []
            page_count = len(reader.pages)
            step = words_per_chunk - overlap_words
            for page_number, page in enumerate(reader.pages, start=1):
                words = (page.extract_text() or '').split()
                chunk_index = 0
                for start in range(0, len(words), step):
                    section = words[start:start + words_per_chunk]
                    if section:
                        chunks.append(RetrievedChunk(
                            document_id=document.pk,
                            document_name=document.title,
                            page_number=page_number,
                            text=' '.join(section),
                            score=0.0,
                            chunk_index=chunk_index,
                        ))
                        chunk_index += 1
                    if start + words_per_chunk >= len(words):
                        break
    except DocumentProcessingError as exc:
        logger.warning(
            'PDF extraction failed (document_id=%s, error_type=%s).',
            document.pk,
            type(exc).__name__,
        )
        raise
    except (PdfReadError, PdfStreamError, OSError, ValueError) as exc:
        logger.warning(
            'PDF extraction failed (document_id=%s, error_type=%s).',
            document.pk,
            type(exc).__name__,
        )
        raise DocumentProcessingError(
            f'{document.title} could not be read. Upload a valid, unencrypted PDF.'
        ) from None

    if not chunks:
        logger.warning(
            'PDF extraction found no selectable text (document_id=%s, pages=%d).',
            document.pk,
            page_count,
        )
        raise DocumentProcessingError(
            f'{document.title} contains no selectable text. Scanned PDFs require OCR.'
        )
    logger.info(
        'PDF extraction completed (document_id=%s, pages=%d, chunks=%d, '
        'extracted_characters=%d).',
        document.pk,
        page_count,
        len(chunks),
        sum(len(chunk.text) for chunk in chunks),
    )
    return chunks


def index_document(document) -> list[RetrievedChunk]:
    if not document.pk:
        raise ValueError('Save a document before indexing its PDF content.')

    chunks = extract_document_chunks(document)
    logger.info(
        'PDF embedding started (document_id=%s, chunks=%d).',
        document.pk,
        len(chunks),
    )
    try:
        embeddings = embed_texts(
            [chunk.text for chunk in chunks],
            task_type=DOCUMENT_TASK_TYPE,
        )
    except GeminiServiceError as exc:
        logger.error(
            'PDF embedding failed (document_id=%s, error_type=%s).',
            document.pk,
            type(exc).__name__,
        )
        raise DocumentProcessingError(
            f'{document.title} was extracted but could not be indexed: {exc}'
        ) from exc

    if len(embeddings) != len(chunks):
        logger.error(
            'PDF embedding count mismatch (document_id=%s, chunks=%d, embeddings=%d).',
            document.pk,
            len(chunks),
            len(embeddings),
        )
        raise DocumentProcessingError(
            f'{document.title} could not be indexed because Gemini returned incomplete embeddings.'
        )

    try:
        with transaction.atomic():
            DocumentChunk.objects.filter(document=document).delete()
            DocumentChunk.objects.bulk_create([
                DocumentChunk(
                    document=document,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    embedding=embedding,
                )
                for chunk, embedding in zip(chunks, embeddings)
            ])
    except DatabaseError:
        logger.exception(
            'PDF chunks could not be stored (document_id=%s, chunks=%d).',
            document.pk,
            len(chunks),
        )
        raise
    logger.info(
        'PDF indexing completed (document_id=%s, stored_chunks=%d, '
        'embedding_dimensions=%d).',
        document.pk,
        len(chunks),
        len(embeddings[0]),
    )
    return [
        RetrievedChunk(
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            text=chunk.text,
            score=chunk.score,
            chunk_index=chunk.chunk_index,
            embedding=embedding,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
