"""Compatibility exports for the former combined RAG module."""

from .services.pdf_processing import (
    DocumentProcessingError,
    RetrievedChunk,
    extract_document_chunks,
    index_document,
)
from .services.retrieval import (
    NoRelevantContextError,
    format_context,
    retrieve_relevant_chunks,
)

__all__ = [
    'DocumentProcessingError',
    'NoRelevantContextError',
    'RetrievedChunk',
    'extract_document_chunks',
    'format_context',
    'index_document',
    'retrieve_relevant_chunks',
]
