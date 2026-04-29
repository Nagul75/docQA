import json
from pathlib import Path

import faiss
import numpy as np

INDEX_DIR = Path("indexes")
INDEX_DIR.mkdir(exist_ok=True)


def save(doc_id: str, chunks: list[str], embeddings: np.ndarray) -> None:
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_DIR / f"{doc_id}.faiss"))
    (INDEX_DIR / f"{doc_id}.chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )


def load(doc_id: str) -> tuple[faiss.Index, list[str]]:
    index_path = INDEX_DIR / f"{doc_id}.faiss"
    chunks_path = INDEX_DIR / f"{doc_id}.chunks.json"
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"No index found for doc_id {doc_id}")
    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    return index, chunks
