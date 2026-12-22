import numpy as np
from openai import OpenAI

from config import EMBED_MODEL


class ModelFailure(Exception):
    """An unusable upstream result."""


def embed(client: OpenAI, texts: list[str]) -> np.ndarray:
    response = client.embeddings.create(model=EMBED_MODEL, input=texts, encoding_format="float")
    rows = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in rows] != list(range(len(texts))):
        raise ModelFailure()
    try:
        vectors = np.array([item.embedding for item in rows], dtype=np.float32)
    except (ValueError, TypeError) as exc:
        raise ModelFailure() from exc
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ModelFailure()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ModelFailure()
    return vectors / norms
