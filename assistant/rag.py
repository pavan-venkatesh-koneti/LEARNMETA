import re
from collections import Counter
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

from materials.models import Document


class DocumentProcessingError(Exception):
    """A safe PDF extraction or retrieval error."""


class NoRelevantContextError(DocumentProcessingError):
    """No uploaded PDF chunks match the question."""


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: int
    document_name: str
    page_number: int
    text: str
    score: int


def extract_document_chunks(document, words_per_chunk=220, overlap_words=40):
    try:
        with document.file.open('rb') as pdf_file:
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                raise DocumentProcessingError(
                    f'{document.title} is password-protected and cannot be read.'
                )
            chunks = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ''
                words = text.split()
                step = words_per_chunk - overlap_words
                for start in range(0, len(words), step):
                    section = words[start:start + words_per_chunk]
                    if section:
                        chunks.append(RetrievedChunk(
                            document_id=document.pk,
                            document_name=document.title,
                            page_number=page_number,
                            text=' '.join(section),
                            score=0,
                        ))
                    if start + words_per_chunk >= len(words):
                        break
    except DocumentProcessingError:
        raise
    except (PdfReadError, PdfStreamError, OSError, ValueError):
        raise DocumentProcessingError(
            f'{document.title} could not be read. Upload a valid, unencrypted PDF.'
        ) from None

    if not chunks:
        raise DocumentProcessingError(
            f'{document.title} contains no selectable text. Scanned PDFs require OCR.'
        )
    return chunks


def retrieve_relevant_chunks(question, user, documents=None, limit=5):
    if documents is None:
        owned_documents = Document.objects.filter(user=user)
    else:
        document_ids = [document.pk for document in documents]
        owned_documents = Document.objects.filter(user=user, pk__in=document_ids)

    all_chunks = []
    errors = []
    for document in owned_documents:
        try:
            all_chunks.extend(extract_document_chunks(document))
        except DocumentProcessingError as exc:
            errors.append(str(exc))

    if not all_chunks:
        if errors:
            raise DocumentProcessingError(' '.join(errors))
        raise DocumentProcessingError(
            'Upload a text-based PDF before asking questions or generating a quiz.'
        )

    query_terms = _terms(question)
    if not query_terms:
        raise NoRelevantContextError(
            'Your question did not include searchable terms from the PDFs.'
        )

    scored_chunks = []
    for chunk in all_chunks:
        word_counts = Counter(_terms(chunk.text))
        score = sum(word_counts[term] for term in query_terms)
        if score:
            scored_chunks.append(RetrievedChunk(
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                text=chunk.text,
                score=score,
            ))

    scored_chunks.sort(key=lambda chunk: chunk.score, reverse=True)
    if not scored_chunks:
        raise NoRelevantContextError(
            'No relevant text was found in your uploaded study materials.'
        )
    return scored_chunks[:limit]


def format_context(chunks):
    return '\n\n'.join(
        f'[Source: {chunk.document_name}, page {chunk.page_number}]\n{chunk.text}'
        for chunk in chunks
    )


def _terms(text):
    return [
        term.casefold()
        for term in re.findall(r'[A-Za-z0-9]+', text)
        if len(term) > 1
    ]
