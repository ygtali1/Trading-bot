import re
from typing import Optional
from base.base_llm import BaseLLMClient
from data.news_client import NewsClient
from rag.embedder import Embedder
from rag.vector_store import VectorStore


class SentimentRetriever:
    """
    RAG tabanlı haber duygu analizi.

    Akış:
    1. NewsClient'tan haber metinleri çek
    2. Embedder ile vektörleştir → VectorStore'a ekle
    3. "crypto market sentiment" sorgusu ile en alakalı haberleri bul
    4. LLM'e gönder → -1 / 0 / 1 skoru al
    """

    _PROMPT_TEMPLATE = """Sen bir kripto para piyasası analistisin.
Aşağıdaki haber başlıklarını oku ve genel piyasa duyarlılığını değerlendir.

Haberler:
{headlines}

Sadece şu üç değerden birini yaz, başka hiçbir şey yazma:
 1  → Haberler genel olarak olumlu, fiyat yükselişini destekliyor
 0  → Haberler nötr veya karışık, net yön yok
-1  → Haberler genel olarak olumsuz, fiyat düşüşünü destekliyor

Cevabın (sadece sayı):"""

    def __init__(self, news_client: NewsClient, llm_client: BaseLLMClient):
        self._news = news_client
        self._llm = llm_client
        self._embedder = Embedder()
        self._store = VectorStore(self._embedder)
        self._cache: dict = {}

    def get_score(self, coin: str) -> int:
        """
        Coin için duygu skoru hesapla.
        Returns:
            int: -1 (olumsuz), 0 (nötr), 1 (olumlu)
        """
        if coin in self._cache:
            print(f"[SentimentRetriever] Cache'den: {coin} → {self._cache[coin]}")
            return self._cache[coin]

        headlines = self._news.fetch(coin)
        if not headlines:
            print(f"[SentimentRetriever] {coin} için haber bulunamadı.")
            return 0

        # VectorStore'a ekle
        self._store.add(headlines)

        # Sorgu ile en alakalı haberleri al
        query = f"{coin} crypto market price sentiment bullish bearish"
        top_results = self._store.search(query, top_k=8)
        top_texts = [text for text, _ in top_results] if top_results else headlines[:8]

        score = self._analyze(top_texts)
        self._cache[coin] = score
        return score

    def clear_cache(self):
        self._cache.clear()
        self._store.clear()

    def _analyze(self, headlines: list) -> int:
        formatted = "\n".join(f"- {h[:200]}" for h in headlines)
        prompt = self._PROMPT_TEMPLATE.format(headlines=formatted)
        response = self._llm.complete(prompt)
        score = self._parse_score(response)
        print(f"[SentimentRetriever] LLM → '{response.strip()}' | skor: {score}")
        return score

    def _parse_score(self, response: str) -> int:
        if not response:
            return 0
        match = re.search(r"-1|0|1", response.strip())
        if match:
            return int(match.group())
        return self._keyword_fallback(response)

    def _keyword_fallback(self, text: str) -> int:
        positive = ["bull", "surge", "rally", "gain", "pump", "adoption", "approval"]
        negative = ["bear", "crash", "dump", "fall", "ban", "hack", "fraud", "lawsuit"]
        lower = text.lower()
        pos = sum(1 for w in positive if w in lower)
        neg = sum(1 for w in negative if w in lower)
        if pos > neg:
            return 1
        elif neg > pos:
            return -1
        return 0
