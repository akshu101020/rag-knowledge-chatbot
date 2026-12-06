"""Persistent FAISS index with add / delete / MMR search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


@dataclass
class ScoredChunk:
    document: Document
    score: float  # relevance in [0, 1], higher is better


class VectorIndex:
    def __init__(self, embeddings: Embeddings, index_dir: Path):
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)
        self._store: FAISS | None = None
        self.load()

    # ----------------------------------------------------------------- persistence
    def load(self) -> None:
        if (self.index_dir / "index.faiss").exists():
            # We only ever load indexes this application wrote itself.
            self._store = FAISS.load_local(
                str(self.index_dir), self.embeddings, allow_dangerous_deserialization=True, normalize_L2=True
            )

    def save(self) -> None:
        if self._store is not None:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            self._store.save_local(str(self.index_dir))

    # ----------------------------------------------------------------- mutation
    def add(self, documents: list[Document], ids: list[str]) -> None:
        if not documents:
            return
        if self._store is None:
            # normalize_L2 makes squared-L2 distance a monotonic function of cosine similarity.
            self._store = FAISS.from_documents(documents, self.embeddings, ids=ids, normalize_L2=True)
        else:
            self._store.add_documents(documents, ids=ids)
        self.save()

    def delete(self, ids: list[str]) -> None:
        if self._store is None or not ids:
            return
        existing = [i for i in ids if i in self._store.index_to_docstore_id.values()]
        if existing:
            self._store.delete(existing)
        if len(self._store.index_to_docstore_id) == 0:
            self.clear()
        else:
            self.save()

    def clear(self) -> None:
        self._store = None
        for name in ("index.faiss", "index.pkl"):
            (self.index_dir / name).unlink(missing_ok=True)

    # ----------------------------------------------------------------- queries
    @property
    def size(self) -> int:
        return 0 if self._store is None else len(self._store.index_to_docstore_id)

    def search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        use_mmr: bool = True,
        mmr_lambda: float = 0.6,
        score_threshold: float = 0.0,
    ) -> list[ScoredChunk]:
        if self._store is None:
            return []
        raw = self._store.similarity_search_with_score(query, k=max(k, fetch_k) if use_mmr else k)
        # Vectors are unit length, so squared L2 distance d2 = 2 - 2*cos  =>  cos = 1 - d2/2.
        scored = [(doc, max(0.0, 1.0 - float(d2) / 2.0)) for doc, d2 in raw]
        scored = [(doc, s) for doc, s in scored if s > 0 and s >= score_threshold]
        if not scored:
            return []
        if not use_mmr:
            return [ScoredChunk(d, s) for d, s in scored[:k]]

        # Maximal Marginal Relevance over the candidates, keeping their relevance scores.
        mmr_docs = self._store.max_marginal_relevance_search(query, k=k, fetch_k=max(k, fetch_k), lambda_mult=mmr_lambda)
        score_by_id = {d.metadata.get("chunk_id"): s for d, s in scored}
        results = [
            ScoredChunk(d, score_by_id[d.metadata.get("chunk_id")])
            for d in mmr_docs
            if d.metadata.get("chunk_id") in score_by_id
        ]
        return sorted(results, key=lambda c: c.score, reverse=True)
