import math
from collections.abc import Sequence

from .gemini import GeminiService


EMBEDDING_BATCH_SIZE = 32
DOCUMENT_TASK_TYPE = 'RETRIEVAL_DOCUMENT'
QUERY_TASK_TYPE = 'RETRIEVAL_QUERY'


def embed_texts(
    texts: Sequence[str],
    task_type: str,
) -> list[list[float]]:
    if not texts:
        return []

    service = GeminiService()
    vectors = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]
        vectors.extend(service.embed_contents(batch, task_type))
    return vectors


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    dot_product = sum(a * b for a, b in zip(left, right))
    return dot_product / (left_norm * right_norm)
