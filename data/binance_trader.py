import ccxt
from typing import Optional, Dict
from base.base_data import BaseDataClient


class BinanceTrader(BaseDataClient):
    """
    Private API key ile gerçek alım satım yapar.
    Sadece DecisionEngine'den çağrılır, direkt kullanılmaz.
    UYARI: testnet=True ile başla, gerçek parayla dikkatli ol!
    """

    def __init__(
            self,
            api_key: str,
            api_secret: str,
            coin: str = "BTC/USDT",
            testnet: bool = True  # Her zaman True ile başla!
    ):
        super().__init__(coin)

        # Binance API bilgileri
        self.__api_key = api_key  # private — dışarı çıkmamalı
        self.__api_secret = api_secret  # private — dışarı çıkmamalı

        # True → testnet (sanal para)
        # False → gerçek para, dikkat!
        self._testnet = testnet

        # Binance bağlantısı
        self._exchange = None

    def connect(self):
        """Binance'e private API ile bağlan."""
        self._exchange = ccxt.binance({
            "apiKey": self.__api_key,
            "secret": self.__api_secret,
            "enableRateLimit": True,
            "options": {
                "defaultType": "spot",
            }
        })

        if self._testnet:
            self._exchange.set_sandbox_mode(True)
            self._log("⚠️  TESTNET modunda — gerçek para yok.")
        else:
            self._log("🔴 CANLI modda — gerçek para!")

    def buy(self, coin: str, usdt_amount: float) -> Optional[Dict]:
        """
        Market emriyle al.
        Args:
            coin: İşlem çifti — örn: "BTC/USDT"
            usdt_amount: Kaç dolarlık al — örn: 100 (100$'lık BTC al)
        Returns:
            Dict: İşlem detayları
        """
        if self._exchange is None:
            self.connect()

        try:
            # Kaç dolarlık BTC almak istiyoruz
            # Önce fiyatı öğren, sonra miktarı hesapla
            ticker = self._exchange.fetch_ticker(coin)
            price = ticker["last"]
            coin_amount = usdt_amount / price

            order = self._exchange.create_market_buy_order(coin, coin_amount)
            self._log(f"✅ ALINDI: {coin} | {coin_amount:.6f} @ ${price:,.2f}")
            return order

        except Exception as e:
            self._log(f"❌ Alım hatası: {e}")
            return None

    def sell(self, coin: str, coin_amount: float) -> Optional[Dict]:
        """
        Market emriyle sat.
        Args:
            coin: İşlem çifti — örn: "BTC/USDT"
            coin_amount: Kaç BTC sat — örn: 0.001
        Returns:
            Dict: İşlem detayları
        """
        if self._exchange is None:
            self.connect()

        try:
            order = self._exchange.create_market_sell_order(coin, coin_amount)
            ticker = self._exchange.fetch_ticker(coin)
            price = ticker["last"]
            self._log(f"✅ SATILDI: {coin} | {coin_amount:.6f} @ ${price:,.2f}")
            return order

        except Exception as e:
            self._log(f"❌ Satış hatası: {e}")
            return None

    def get_balance(self) -> Dict:
        """
        Hesap bakiyesini döndür.
        Returns:
            Dict: Her coin için bakiye
        """
        if self._exchange is None:
            self.connect()

        try:
            balance = self._exchange.fetch_balance()
            usdt = balance["USDT"]["free"] if "USDT" in balance else 0
            btc = balance["BTC"]["free"] if "BTC" in balance else 0
            self._log(f"Bakiye → USDT: ${usdt:,.2f} | BTC: {btc:.6f}")
            return balance["total"]

        except Exception as e:
            self._log(f"❌ Bakiye alınamadı: {e}")
            return {}

    def cancel_order(self, order_id: str, coin: str) -> bool:
        """
        Bekleyen emri iptal et.
        Args:
            order_id: İptal edilecek emir ID'si
            coin: İşlem çifti
        Returns:
            bool: Başarılı mı
        """
        if self._exchange is None:
            self.connect()

        try:
            self._exchange.cancel_order(order_id, coin)
            self._log(f"Emir iptal edildi: {order_id}")
            return True

        except Exception as e:
            self._log(f"❌ İptal hatası: {e}")
            return False

    def fetch(self) -> Dict:
        """BaseDataClient gereksinimi — bakiye döndürür."""
        return self.get_balance()