import numpy as np
from typing import List, Tuple
from rag.embedder import Embedder


class VectorStore:
    """
    Haber metinlerini ve vektörlerini bellekte tutar.
    Cosine similarity ile en benzer haberleri döndürür.
    Basit in-memory implementasyon — dış bağımlılık yok.
    """

    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._texts: List[str] = []
        self._vectors: np.ndarray = None

    def add(self, texts: List[str]):
        """
        Metinleri vektöre çevir ve depoya ekle.
        Her yeni haber seti geldiğinde çağrılır.
        """
        if not texts:
            return

        self._texts = texts
        self._vectors = self._embedder.embed(texts)
        print(f"[VectorStore] {len(texts)} metin eklendi.")

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Sorguya en benzer metinleri döndür.
        Args:
            query: Aranacak metin
            top_k: Kaç sonuç dönsün
        Returns:
            List[(metin, benzerlik_skoru)]
        """
        if self._vectors is None or len(self._texts) == 0:
            return []

        query_vec = self._embedder.embed_one(query)
        scores = self._cosine_similarity(query_vec, self._vectors)
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self._texts[i], float(scores[i])) for i in top_indices]

    def is_empty(self) -> bool:
        return len(self._texts) == 0

    def clear(self):
        self._texts = []
        self._vectors = None

    @staticmethod
    def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Query vektörü ile her satır arasındaki cosine similarity."""
        q_norm = np.linalg.norm(query)
        if q_norm == 0:
            return np.zeros(len(matrix))
        m_norms = np.linalg.norm(matrix, axis=1)
        m_norms[m_norms == 0] = 1e-10
        return (matrix @ query) / (m_norms * q_norm)
