

import ccxt

import pandas as pd
import threading
import time
from typing import Callable, Optional
from base.base_data import BaseDataClient


class BinanceLive(BaseDataClient):
    """
    WebSocket ile Binance'e bağlanır, anlık fiyatı sürekli dinler.
    Bot çalışırken sürekli açık kalır.
    """

    def __init__(self, coin: str = "BTC/USDT", interval: str = "1h"):
        super().__init__(coin, interval)

        # Binance bağlantısı
        self._exchange = None

        # En son gelen fiyat
        self._latest_price: Optional[float] = None

        # En son gelen OHLCV verisi
        self._latest_ohlcv: Optional[pd.DataFrame] = None

        # Arka plan thread'i çalışıyor mu
        self._running = False

        # Arka plan thread'i
        self._thread: Optional[threading.Thread] = None

        # Yeni fiyat geldiğinde çağrılacak fonksiyon
        self._callback: Optional[Callable] = None

    def connect(self):
        """Binance'e bağlan. Public API, key gerekmez."""
        self._exchange = ccxt.binance({
            "enableRateLimit": True,
        })
        self._log("Binance'e bağlandı.")

    def subscribe(self, callback: Optional[Callable] = None):
        """
        Canlı fiyat akışına abone ol.
        callback → her yeni fiyatta çağrılacak fonksiyon
        Örnek: live.subscribe(callback=lambda price: print(price))
        """
        self._callback = callback
        self._running = True

        # Arka planda çalışan thread başlat
        # daemon=True → ana program kapanınca thread de kapanır
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        self._log(f"{self._coin} fiyat akışı başlatıldı.")

    def get_price(self) -> Optional[float]:
        """
        En son anlık fiyatı döndür.
        Returns:
            float: Son fiyat — örn: 43250.5
        """
        if self._exchange is None:
            self.connect()

        try:
            ticker = self._exchange.fetch_ticker(self._coin)
            self._latest_price = ticker["last"]
            return self._latest_price
        except Exception as e:
            self._log(f"❌ Fiyat alınamadı: {e}")
            # Hata olursa en son bilinen fiyatı döndür
            return self._latest_price

    def get_latest_ohlcv(self, limit: int = 100) -> Optional[pd.DataFrame]:
        """
        En son OHLCV mumlarını döndür.
        DecisionEngine her karar öncesi bunu çağırır.
        Args:
            limit: Kaç mum — varsayılan 100
        Returns:
            DataFrame: Son 100 mum
        """
        if self._exchange is None:
            self.connect()

        try:
            raw = self._exchange.fetch_ohlcv(
                symbol=self._coin,
                timeframe=self._interval,
                limit=limit
            )
            df = self._parse_ohlcv(raw)
            self._latest_ohlcv = df
            return df
        except Exception as e:
            self._log(f"❌ OHLCV alınamadı: {e}")
            return self._latest_ohlcv

    def stop(self):
        """Canlı fiyat akışını durdur."""
        self._running = False
        self._log("Fiyat akışı durduruldu.")

    def fetch(self) -> pd.DataFrame:
        """BaseDataClient gereksinimi — get_latest_ohlcv çağırır."""
        return self.get_latest_ohlcv()

    # ─── Private Methodlar ───────────────────────────────────

    def _poll_loop(self):
        """
        Arka planda her 10 saniyede bir fiyat çeken döngü.
        subscribe() çağrıldığında thread içinde başlar.
        """
        while self._running:
            try:
                price = self.get_price()
                self._on_message(price)
            except Exception as e:
                self._log(f"Poll hatası: {e}")
            time.sleep(10)  # 10 saniyede bir güncelle

    def _on_message(self, price: Optional[float]):
        """
        Yeni fiyat geldiğinde çağrılır.
        Eğer callback verilmişse onu da çağırır.
        """
        if price is not None:
            self._log(f"{self._coin} → ${price:,.2f}")
            if self._callback:
                self._callback(price)

    def _parse_ohlcv(self, raw: list) -> pd.DataFrame:
        """
        Binance'den gelen ham listeyi temiz DataFrame'e çevir.
        Ham veri: [[timestamp, open, high, low, close, volume], ...]
        """
        df = pd.DataFrame(
            raw,
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df = df.astype(float)
        df.dropna(inplace=True)
        return df