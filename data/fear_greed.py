import requests
import time
from typing import Optional


class FearGreedClient:
    """
    alternative.me API'sinden Kripto Korku ve Açgözlülük endeksini çeker.

    Endeks değerleri:
    0  - 24  → Aşırı Korku  (piyasa çok kötümser, alım fırsatı olabilir)
    25 - 49  → Korku        (temkinli ol)
    50 - 74  → Açgözlülük  (dikkatli ol)
    75 - 100 → Aşırı Açgözlülük (balon olabilir, sat sinyali)
    """

    def __init__(self):
        # API adresi
        self._api_url = "https://api.alternative.me/fng/"

        # Cache — her sorguda API'ye gitmesin
        self._cache_value: Optional[int] = None
        self._cache_label: Optional[str] = None

        # Cache'in ne zaman dolduğunu tut
        self._cache_time: float = 0

        # 1 saat — endeks günde bir güncellenir, 1 saat yeterli
        self._cache_ttl = 3600

    def get_index(self) -> int:
        """
        Güncel Fear & Greed endeks değerini döndür.
        Returns:
            int: 0-100 arası değer
        """
        # Cache dolmadıysa API'ye gitme
        self._refresh_if_needed()

        # API'ye ulaşılamazsa nötr döndür (50)
        return self._cache_value or 50

    def get_label(self) -> str:
        """
        Endeksin okunabilir etiketi.
        Returns:
            str: 'Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'
        """
        self._refresh_if_needed()
        return self._cache_label or "Neutral"

    def get_normalized(self) -> float:
        """
        Modele girebilmesi için 0-1 arası normalize et.
        Örn: 75 → 0.75
        Returns:
            float: 0.0 - 1.0
        """
        return self.get_index() / 100.0

    def get_signal(self) -> int:
        """
        Endeksi al/sat sinyaline çevir.
        Diğer sinyallerle birleştirmek için kullanılır.
        Returns:
             1 → Aşırı Korku (al fırsatı)
             0 → Nötr
            -1 → Aşırı Açgözlülük (sat sinyali)
        """
        index = self.get_index()

        if index <= 25:
            return 1  # Aşırı korku → al
        elif index >= 75:
            return -1  # Aşırı açgözlülük → sat
        else:
            return 0  # Nötr → bekle

    # ─── Private Methodlar ───────────────────────────────────

    def _refresh_if_needed(self):
        """
        Cache süresi dolduysa API'den yenile.
        1 saat dolmadıysa API'ye gitme.
        """
        # Cache hâlâ geçerliyse çık
        cache_gecerli = (time.time() - self._cache_time) < self._cache_ttl
        if cache_gecerli and self._cache_value is not None:
            return

        try:
            response = requests.get(self._api_url, timeout=10)
            data = response.json()

            # API'den gelen veriyi parse et
            self._cache_value = int(data["data"][0]["value"])
            self._cache_label = data["data"][0]["value_classification"]
            self._cache_time = time.time()

            print(f"[FearGreedClient] Endeks: {self._cache_value} — {self._cache_label}")

        except Exception as e:
            print(f"[FearGreedClient] ❌ API hatası: {e}")