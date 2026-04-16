import numpy as np
import pandas as pd
from typing import Tuple
from features.labeler import Labeler
from features.technical import TechnicalFeatures


class Dataset:
    """
    Ham OHLCV verisinden model için hazır X, y oluşturur.
    TechnicalFeatures + Labeler'ı birleştirir.

    Kullanım:
        ds = Dataset(df_raw)
        X_train, X_test, y_train, y_test = ds.build()
    """

    def __init__(
        self,
        df_raw: pd.DataFrame,
        label_period: int = 24,
        label_threshold: float = 0.02,
        train_ratio: float = 0.8,
    ):
        self._df_raw = df_raw
        self._label_period = label_period
        self._label_threshold = label_threshold
        self._train_ratio = train_ratio
        self._labeler = Labeler(period=label_period, threshold=label_threshold)
        self._feature_cols = None

    def build(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Veriyi işle, etiketle, train/test olarak böl.
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Teknik indikatörler
        df_features = TechnicalFeatures(self._df_raw).calculate()

        # Etiketleme
        df_labeled = self._labeler.label(df_features)
        X, y = self._labeler.get_X_y(df_labeled)
        self._feature_cols = list(X.columns)

        # Train / test böl (shuffle yok — zaman serisi)
        split = int(len(X) * self._train_ratio)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        print(f"[Dataset] Eğitim: {len(X_train)}, Test: {len(X_test)}, "
              f"Özellikler: {len(self._feature_cols)}")
        return X_train, X_test, y_train, y_test

    def get_feature_cols(self) -> list:
        """build() sonrası kullanılacak özellik kolonları."""
        return self._feature_cols or []

    def get_labeler(self) -> Labeler:
        return self._labeler
