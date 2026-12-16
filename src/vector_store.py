"""Embedding and a small cosine-similarity vector store persisted on disk."""
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from . import config


class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot create embeddings: no document chunks were supplied.")
        vectors = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype="float32")

    def embed_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("Please enter a non-empty question.")
        vector = self.model.encode(
            config.QUERY_PREFIX + query.strip(),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vector, dtype="float32")


def data_fingerprint(data_dir: Path) -> str:
    """Hash PDF contents and settings so stale indexes are rebuilt reliably."""
    digest = hashlib.sha256()
    pdfs = sorted(
        (path for path in data_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.lower(),
    ) if data_dir.exists() else []

    for pdf in pdfs:
        digest.update(pdf.name.encode("utf-8"))
        with pdf.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)

    settings = (
        config.EMBEDDING_MODEL,
        config.QUERY_PREFIX,
        str(config.CHUNK_SIZE),
        str(config.CHUNK_OVERLAP),
    )
    digest.update("|".join(settings).encode("utf-8"))
    return digest.hexdigest()


class VectorStore:
    def __init__(self, embeddings: np.ndarray, chunks: List[Dict]):
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.chunks = chunks
        if self.embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")
        if len(self.embeddings) != len(self.chunks):
            raise ValueError("The number of embeddings does not match the number of chunks.")
        if len(self.chunks) == 0:
            raise ValueError("The vector store cannot be empty.")

    def search(self, query_vec: np.ndarray, top_k: int) -> List[Tuple[Dict, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        query_vec = np.asarray(query_vec, dtype="float32").reshape(-1)
        if query_vec.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "Query embedding dimension does not match the stored document embeddings. "
                "Rebuild the index if you changed the embedding model."
            )

        scores = self.embeddings @ query_vec
        count = min(top_k, len(scores))
        if count == len(scores):
            indices = np.argsort(-scores)
        else:
            indices = np.argpartition(-scores, count - 1)[:count]
            indices = indices[np.argsort(-scores[indices])]
        return [(self.chunks[int(index)], float(scores[index])) for index in indices]

    def save(self, index_dir: Path, fingerprint: str) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)

        embeddings_tmp = index_dir / "embeddings.tmp.npy"
        chunks_tmp = index_dir / "chunks.tmp.json"
        meta_tmp = index_dir / "meta.tmp.json"

        np.save(embeddings_tmp, self.embeddings, allow_pickle=False)
        chunks_tmp.write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8"
        )
        meta_tmp.write_text(
            json.dumps({"fingerprint": fingerprint}, indent=2), encoding="utf-8"
        )

        embeddings_tmp.replace(index_dir / "embeddings.npy")
        chunks_tmp.replace(index_dir / "chunks.json")
        # Write metadata last; it marks the cache as complete.
        meta_tmp.replace(index_dir / "meta.json")

    @classmethod
    def load(cls, index_dir: Path, fingerprint: str):
        meta_path = index_dir / "meta.json"
        embeddings_path = index_dir / "embeddings.npy"
        chunks_path = index_dir / "chunks.json"
        if not all(path.exists() for path in (meta_path, embeddings_path, chunks_path)):
            return None

        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("fingerprint") != fingerprint:
                return None
            embeddings = np.load(embeddings_path, allow_pickle=False)
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            return cls(embeddings, chunks)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"Cached index is invalid and will be rebuilt: {exc}")
            return None
