import logging
import re
from collections import Counter

from django.db.models import Prefetch

from materials.models import Document, DocumentChunk

from .embeddings import QUERY_TASK_TYPE, cosine_similarity, embed_texts
from .pdf_processing import DocumentProcessingError, RetrievedChunk, index_document

logger = logging.getLogger(__name__)


class NoRelevantContextError(DocumentProcessingError):
    """The question contains no searchable terms or the user's PDFs are empty."""


def retrieve_relevant_chunks(question, user, documents=None, limit=5):
    if documents is None:
        owned_documents = Document.objects.filter(user=user)
    else:
        document_ids = [document.pk for document in documents]
        owned_documents = Document.objects.filter(user=user, pk__in=document_ids)
    owned_documents = owned_documents.prefetch_related(
        Prefetch('chunks', queryset=DocumentChunk.objects.order_by(
            'page_number',
            'chunk_index',
        ))
    )
    owned_documents = list(owned_documents)

    all_chunks = []
    errors = []
    for document in owned_documents:
        stored_chunks = list(document.chunks.all())
        if not stored_chunks:
            try:
                all_chunks.extend(index_document(document))
            except DocumentProcessingError as exc:
                logger.warning(
                    'PDF retrieval could not index a document '
                    '(document_id=%s, error_type=%s).',
                    document.pk,
                    type(exc).__name__,
                )
                errors.append(str(exc))
            continue
        all_chunks.extend(
            RetrievedChunk(
                document_id=document.pk,
                document_name=document.title,
                page_number=chunk.page_number,
                text=chunk.text,
                score=0.0,
                chunk_index=chunk.chunk_index,
                embedding=chunk.embedding,
            )
            for chunk in stored_chunks
        )

    if not all_chunks:
        if errors:
            logger.error(
                'PDF retrieval has no indexed chunks (user_id=%s, documents=%d, '
                'failed_documents=%d).',
                user.pk,
                len(owned_documents),
                len(errors),
            )
            raise DocumentProcessingError(' '.join(errors))
        logger.warning(
            'PDF retrieval found no uploaded documents (user_id=%s).',
            user.pk,
        )
        raise DocumentProcessingError(
            'Upload a text-based PDF before asking questions or generating a quiz.'
        )

    if not _terms(question):
        logger.warning(
            'PDF retrieval question has no searchable terms (user_id=%s).',
            user.pk,
        )
        raise NoRelevantContextError(
            'Your question did not include searchable terms from the PDFs.'
        )

    query_embedding = embed_texts([question], task_type=QUERY_TASK_TYPE)[0]
    query_terms = set(_terms(question))
    scored_chunks = []
    for chunk in all_chunks:
        stored_embedding = chunk.embedding
        if not stored_embedding:
            continue
        similarity = cosine_similarity(query_embedding, stored_embedding)
        word_counts = Counter(_terms(chunk.text))
        lexical_overlap = len(query_terms.intersection(word_counts)) / len(query_terms)
        scored_chunks.append(RetrievedChunk(
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            text=chunk.text,
            score=similarity + lexical_overlap * 0.05,
            chunk_index=chunk.chunk_index,
        ))

    scored_chunks.sort(key=lambda chunk: chunk.score, reverse=True)
    if not scored_chunks:
        logger.error(
            'PDF retrieval found no usable embeddings (user_id=%s, documents=%d, '
            'chunks=%d).',
            user.pk,
            len(owned_documents),
            len(all_chunks),
        )
        raise DocumentProcessingError(
            'No usable PDF embeddings were found. Re-upload the document to rebuild its index.'
        )
    results = scored_chunks[:limit]
    logger.info(
        'PDF retrieval completed (user_id=%s, documents=%d, indexed_chunks=%d, '
        'returned_chunks=%d, top_score=%.4f).',
        user.pk,
        len(owned_documents),
        len(all_chunks),
        len(results),
        results[0].score,
    )
    return results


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
