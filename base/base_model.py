from abc import ABC, abstractmethod
import pandas as pd
from typing import Union
import numpy as np


class BaseModel(ABC):
    """
    LSTMTrainer ve XGBoostModel buradan türer.
    DecisionEngine hangi modeli kullandığını bilmek zorunda kalmaz.
    """

    def __init__(self):
        # Eğitilmiş model buraya kaydedilir
        self._model = None

        # Model eğitildi mi
        self._is_trained = False

    @abstractmethod
    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]):
        """
        Modeli eğit.
        X → özellikler (RSI, MACD, duygu skoru vs.)
        y → etiketler (-1 sat, 0 bekle, 1 al)
        """
        pass

    @abstractmethod
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> int:
        """
        Tahmin yap.
        Döndürdüğü değer:
         1 → AL
         0 → BEKLE
        -1 → SAT
        """
        pass

    @abstractmethod
    def save(self, path: str):
        """Eğitilmiş modeli diske kaydet."""
        pass

    @abstractmethod
    def load(self, path: str):
        """Kaydedilmiş modeli diskten yükle."""
        pass

    def is_trained(self) -> bool:
        """Model eğitildi mi?"""
        return self._is_trained

    def _log(self, msg: str):
        print(f"[{self.__class__.__name__}] {msg}")

    def _check_trained(self):
        """Predict'ten önce model eğitildi mi kontrol et."""
        if not self._is_trained:
            raise RuntimeError(f"{self.__class__.__name__} henüz eğitilmedi. Önce train() çağır.")