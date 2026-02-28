from abc import ABC, abstractmethod
import pandas as pd


class BaseDataClient(ABC):
    """
    Tüm veri çekme classlarının soyut şablonu.
    BinanceHistorical, BinanceLive, BinanceTrader buradan türer.
    """

    def __init__(self, coin: str = "BTC/USDT", interval: str = "1h"):
        self._coin = coin
        self._interval = interval

    @abstractmethod
    def fetch(self) -> pd.DataFrame:
        pass

    @abstractmethod
    def connect(self):
        pass

    def _log(self, msg: str):
        print(f"[{self.__class__.__name__}] {msg}")

    def _validate_df(self, df: pd.DataFrame) -> bool:
        if df is None or df.empty:
            self._log("⚠️ DataFrame boş geldi.")
            return False
        return True