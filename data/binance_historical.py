import ccxt
import pandas as pd
from datetime import datetime
from base.base_data import BaseDataClient


class BinanceHistorical(BaseDataClient):
    """
    Binance'den geçmiş OHLCV verisini çeker.
    Sadece model eğitimi için kullanılır, bir kez çalışır.
    """

    def __init__(self, coin: str = "BTC/USDT", interval: str = "1h", limit: int = 1000):
        super().__init__(coin, interval)
        self.limit = limit
        self.exchange = None

    def connect(self):
        """Binance'e bağlan (public, API key gerekmez)."""
        self.exchange = ccxt.binance({
            "enableRateLimit": True,
        })
        print(f"[BinanceHistorical] Binance'e bağlandı.")

    def fetch(self) -> pd.DataFrame:
        """
        Geçmiş OHLCV verisini çek.
        Returns:
            DataFrame: timestamp, open, high, low, close, volume kolonları
        """
        if self.exchange is None:
            self.connect()

        print(f"[BinanceHistorical] {self.coin} için son {self.limit} mum çekiliyor...")

        raw = self.exchange.fetch_ohlcv(
            symbol=self.coin,
            timeframe=self.interval,
            limit=self.limit
        )

        df = self._parse_ohlcv(raw)
        print(f"[BinanceHistorical] {len(df)} satır veri alındı.")
        return df

    def fetch_range(self, start: str, end: str) -> pd.DataFrame:
        """
        Belirli tarih aralığında veri çek.
        Args:
            start: Başlangıç tarihi, örn: "2024-01-01"
            end: Bitiş tarihi, örn: "2024-12-31"
        Returns:
            DataFrame
        """
        if self.exchange is None:
            self.connect()

        since = self.exchange.parse8601(f"{start}T00:00:00Z")
        all_data = []

        print(f"[BinanceHistorical] {start} - {end} aralığı çekiliyor...")

        while True:
            raw = self.exchange.fetch_ohlcv(
                symbol=self.coin,
                timeframe=self.interval,
                since=since,
                limit=1000
            )

            if not raw:
                break

            all_data.extend(raw)
            last_ts = raw[-1][0]
            since = last_ts + 1

            last_date = datetime.utcfromtimestamp(last_ts / 1000).strftime("%Y-%m-%d")
            if last_date >= end:
                break

        df = self._parse_ohlcv(all_data)
        print(f"[BinanceHistorical] Toplam {len(df)} satır alındı.")
        return df

    def _parse_ohlcv(self, raw: list) -> pd.DataFrame:
        """Ham OHLCV listesini temiz DataFrame'e çevir."""
        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df = df.astype(float)
        df.dropna(inplace=True)
        return df