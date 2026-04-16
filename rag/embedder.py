import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List


class Embedder:
    """
    Metinleri sayısal vektöre dönüştürür.
    TF-IDF kullanır — ağır model gerekmez, hızlı çalışır.
    VectorStore bu vektörleri depolar ve benzerlik araması yapar.
    """

    def __init__(self, max_features: int = 500):
        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._fitted = False

    def fit(self, texts: List[str]):
        """
        Vocabulary oluştur.
        Tüm haber metinleri üzerinde bir kez çağrılır.
        """
        if not texts:
            return
        self._vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Metin listesini vektör matrisine dönüştür.
        Returns:
            np.ndarray: (n_texts, n_features)
        """
        if not self._fitted:
            self.fit(texts)

        matrix = self._vectorizer.transform(texts)
        return matrix.toarray()

    def embed_one(self, text: str) -> np.ndarray:
        """Tek metni vektöre dönüştür."""
        return self.embed([text])[0]

    def is_fitted(self) -> bool:
        return self._fitted
