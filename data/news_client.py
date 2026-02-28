import feedparser
import time
from typing import List, Dict, Optional


class NewsClient:
    """
    CoinDesk, CoinTelegraph gibi sitelerden RSS ile haber çeker.
    30 dakikada bir cache'i günceller, gereksiz istek atmaz.
    """

    def __init__(self):
        # Haber kaynakları — RSS feed linkleri
        self._feeds = [
            "https://cointelegraph.com/rss",
            "https://coindesk.com/arc/outboundfeeds/rss/",
            "https://cryptonews.com/news/feed/",
        ]

        # Cache — aynı coin için tekrar istek atmamak için
        self._cache: Dict[str, List] = {}

        # Cache'in ne zaman dolduğunu tut
        self._cache_time: Dict[str, float] = {}

        # 30 dakika — cache süresi
        self._cache_ttl = 1800

    def fetch(self, coin: str = "bitcoin") -> List[str]:
        """
        Belirli bir coin ile ilgili haberleri çek.
        Args:
            coin: Aranacak kelime — "bitcoin", "ethereum"
        Returns:
            List[str]: Haber metinleri listesi
        """
        cache_key = coin.lower()

        # Cache hâlâ geçerliyse tekrar istek atma
        if self._is_cache_valid(cache_key):
            print(f"[NewsClient] Cache'den döndürüldü: {coin}")
            return self._cache[cache_key]

        print(f"[NewsClient] {coin} haberleri çekiliyor...")
        haberler = []

        for feed_url in self._feeds:
            try:
                parsed = feedparser.parse(feed_url)

                for entry in parsed.entries[:15]:
                    title = entry.get("title", "")
                    summary = entry.get("summary", "")
                    content = f"{title}. {summary}"

                    # Sadece coin ile ilgili haberleri al
                    if self._is_related(coin, content):
                        # Max 500 karakter — LLM token tasarrufu
                        haberler.append(content[:500])

            except Exception as e:
                print(f"[NewsClient] ❌ Feed hatası ({feed_url}): {e}")

        # Cache'e kaydet
        self._cache[cache_key] = haberler
        self._cache_time[cache_key] = time.time()

        print(f"[NewsClient] {len(haberler)} haber bulundu.")
        return haberler

    def fetch_latest(self, n: int = 20) -> List[Dict]:
        """
        Tüm feedlerden en son N haberi çek.
        Coin filtresi yok, genel kripto haberleri.
        Args:
            n: Kaç haber dönsün
        Returns:
            List[Dict]: title, summary, source içeren dict listesi
        """
        haberler = []

        for feed_url in self._feeds:
            try:
                parsed = feedparser.parse(feed_url)

                # Her feed'den eşit sayıda al
                limit = n // len(self._feeds) + 1

                for entry in parsed.entries[:limit]:
                    haberler.append({
                        "title": entry.get("title", ""),
                        "summary": entry.get("summary", "")[:300],
                        "published": entry.get("published", ""),
                        "source": feed_url,
                    })

            except Exception as e:
                print(f"[NewsClient] ❌ Feed hatası: {e}")

        return haberler[:n]

    def get_raw_texts(self, coin: str) -> List[str]:
        """
        RAG pipeline için düz metin listesi döndür.
        VectorStore.add() bunu kullanır.
        """
        return self.fetch(coin)

    # ─── Private Methodlar ───────────────────────────────────

    def _is_cache_valid(self, key: str) -> bool:
        """
        Cache süresi dolmadıysa True döndür.
        30 dakika geçmediyse tekrar istek atma.
        """
        if key not in self._cache_time:
            return False
        return (time.time() - self._cache_time[key]) < self._cache_ttl

    def _is_related(self, coin: str, text: str) -> bool:
        """
        Haber coin ile ilgili mi kontrol et.
        Örn: "bitcoin" için "BTC", "satoshi" da geçerli.
        """
        # Her coin için alakalı anahtar kelimeler
        keywords = {
            "bitcoin":  ["btc", "bitcoin", "satoshi", "halving"],
            "ethereum": ["eth", "ethereum", "vitalik", "defi", "erc"],
            "solana":   ["sol", "solana"],
            "bnb":      ["bnb", "binance coin"],
            "xrp":      ["xrp", "ripple"],
        }

        # Coin için tanımlı keyword yoksa coin adını kullan
        coin_keys = keywords.get(coin.lower(), [coin.lower()])
        text_lower = text.lower()

        return any(k in text_lower for k in coin_keys)