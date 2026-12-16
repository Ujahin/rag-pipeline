"""Connect PDF ingestion, embeddings, retrieval, and Groq answer generation."""
from typing import Dict, List, Tuple

from . import config
from .ingest import ingest_directory
from .llm import GroqLLM
from .vector_store import Embedder, VectorStore, data_fingerprint


class RAGPipeline:
    def __init__(self, rebuild: bool = False):
        # Validate the API key before downloading a model or building an index.
        config.validate_settings()
        self.llm = GroqLLM()
        self.embedder = Embedder()
        self.store = self._get_store(rebuild)

    def _get_store(self, rebuild: bool) -> VectorStore:
        fingerprint = data_fingerprint(config.DATA_DIR)
        if not rebuild:
            store = VectorStore.load(config.INDEX_DIR, fingerprint)
            if store is not None:
                print(f"Loaded cached index ({len(store.chunks)} chunks).")
                return store

        print("Building index (this may take a while on the first run) ...")
        chunks = ingest_directory(
            config.DATA_DIR, config.CHUNK_SIZE, config.CHUNK_OVERLAP
        )
        embeddings = self.embedder.embed_documents([chunk["text"] for chunk in chunks])
        store = VectorStore(embeddings, chunks)
        store.save(config.INDEX_DIR, fingerprint)
        print(f"Index saved ({len(chunks)} chunks).")
        return store

    def retrieve(
        self, question: str, top_k: int = config.TOP_K
    ) -> List[Tuple[Dict, float]]:
        if not question.strip():
            raise ValueError("Please enter a question.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        query_vector = self.embedder.embed_query(question)
        return self.store.search(query_vector, top_k)

    def ask(self, question: str, top_k: int = config.TOP_K):
        results = self.retrieve(question, top_k)
        answer = self.llm.answer(question, results)
        return answer, results
