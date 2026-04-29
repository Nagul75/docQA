import numpy as np
from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"


def embed_texts(texts: list[str]) -> np.ndarray:
    client = OpenAI()
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([item.embedding for item in response.data], dtype="float32")
