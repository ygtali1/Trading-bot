from typing import Optional


class SentimentFeatures:
    """
    RAG'dan gelen duygu skorunu ve Fear&Greed endeksini birleştirip
    tek bir sayıya dönüştürür.
    Model bunu "piyasa hissi" olarak kullanır.
    """

    def __init__(self, retriever, fear_greed_client):
        # SentimentRetriever — haber duygu analizi yapar
        self._retriever = retriever

        # FearGreedClient — korku/açgözlülük endeksi
        self._fear_greed = fear_greed_client

        # Son hesaplanan skorlar — cache için
        self._last_rag_score: Optional[int] = None
        self._last_fg_score: Optional[int] = None

    def calculate(self, coin: str) -> dict:
        """
        Tüm duygu sinyallerini hesapla ve döndür.
        Args:
            coin: Hangi coin — "bitcoin", "ethereum"
        Returns:
            dict: Tüm duygu skorları
        """
        print(f"[SentimentFeatures] {coin} için duygu analizi yapılıyor...")

        # RAG'dan haber duygu skoru al
        rag_score = self._retriever.get_score(coin)
        self._last_rag_score = rag_score

        # Fear & Greed endeksini al
        fg_score = self._fear_greed.get_normalized()
        fg_signal = self._fear_greed.get_signal()
        self._last_fg_score = fg_signal

        # İkisini birleştir
        combined = self._combine(rag_score, fg_signal)

        result = {
            "rag_score": rag_score,  # -1, 0, 1
            "fear_greed_normalized": fg_score,  # 0.0 - 1.0
            "fear_greed_signal": fg_signal,  # -1, 0, 1
            "combined_score": combined,  # -1, 0, 1
            "fear_greed_label": self._fear_greed.get_label(),
        }

        print(f"[SentimentFeatures] Sonuç: {result}")
        return result

    def get_score(self) -> float:
        """
        Son hesaplanan combined skoru döndür.
        DecisionEngine bunu tek değer olarak kullanır.
        Returns:
            float: -1.0 ile 1.0 arası
        """
        if self._last_rag_score is None or self._last_fg_score is None:
            return 0.0

        return self._combine(self._last_rag_score, self._last_fg_score)

    # ─── Private Methodlar ───────────────────────────────────

    def _combine(self, rag_score: int, fg_signal: int) -> int:
        """
        RAG skoru ve Fear&Greed sinyalini birleştir.

        İkisi de aynı yönü gösteriyorsa güçlü sinyal:
        rag=1  + fg=1  → 1  (AL)
        rag=-1 + fg=-1 → -1 (SAT)

        Farklı yön gösteriyorsa nötr:
        rag=1  + fg=-1 → 0  (BEKLE)
        rag=-1 + fg=1  → 0  (BEKLE)

        Biri nötrse diğerine bak:
        rag=0  + fg=1  → 1  (AL)
        rag=1  + fg=0  → 1  (AL)
        """
        toplam = rag_score + fg_signal

        if toplam >= 2:
            return 1  # İkisi de AL diyor
        elif toplam <= -2:
            return -1  # İkisi de SAT diyor
        elif toplam == 1:
            return 1  # Biri AL, biri nötr → AL
        elif toplam == -1:
            return -1  # Biri SAT, biri nötr → SAT
        else:
            return 0  # Çelişkili veya ikisi nötr → BEKLE