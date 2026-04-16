import os
import joblib
import numpy as np
import pandas as pd
from typing import Union
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from base.base_model import BaseModel


class XGBoostModel(BaseModel):
    """
    XGBoost tabanlı üç sınıflı sınıflandırıcı.
    Çıktı: -1 (SAT), 0 (BEKLE), 1 (AL)
    """

    _LABEL_MAP = {-1: 0, 0: 1, 1: 2}
    _REVERSE_MAP = {0: -1, 1: 0, 2: 1}

    def __init__(self, n_estimators: int = 300, max_depth: int = 6, learning_rate: float = 0.05):
        super().__init__()
        self._clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            use_label_encoder=False,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=42,
        )
        self._feature_names = None

    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]):
        self._log(f"Eğitim başlıyor... X={X.shape}")
        if isinstance(X, pd.DataFrame):
            self._feature_names = list(X.columns)
            X = X.values
        y_encoded = np.array([self._LABEL_MAP[int(v)] for v in y])
        self._clf.fit(X, y_encoded)
        self._is_trained = True
        self._log("Eğitim tamamlandı.")

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> int:
        self._check_trained()
        if isinstance(X, pd.DataFrame):
            X = X.values
        row = X[-1:] if X.ndim == 2 else X.reshape(1, -1)
        pred = self._clf.predict(row)[0]
        return self._REVERSE_MAP[int(pred)]

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        self._check_trained()
        if isinstance(X, pd.DataFrame):
            X = X.values
        row = X[-1:] if X.ndim == 2 else X.reshape(1, -1)
        return self._clf.predict_proba(row)[0]

    def evaluate(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> dict:
        self._check_trained()
        if isinstance(X, pd.DataFrame):
            X = X.values
        y_encoded = np.array([self._LABEL_MAP[int(v)] for v in y])
        preds_encoded = self._clf.predict(X)
        preds = np.array([self._REVERSE_MAP[int(p)] for p in preds_encoded])
        accuracy = (preds == np.array(y)).mean()
        self._log(f"Test doğruluğu: {accuracy:.3f}")
        print(classification_report(y, preds, labels=[-1, 0, 1], target_names=["SAT", "BEKLE", "AL"]))
        return {"accuracy": accuracy}

    def feature_importance(self) -> dict:
        self._check_trained()
        importances = self._clf.feature_importances_
        names = self._feature_names or [f"f{i}" for i in range(len(importances))]
        return dict(sorted(zip(names, importances), key=lambda x: x[1], reverse=True))

    def save(self, path: str):
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"clf": self._clf, "feature_names": self._feature_names, "is_trained": self._is_trained}, path)
        self._log(f"Kaydedildi: {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self._clf = data["clf"]
        self._feature_names = data["feature_names"]
        self._is_trained = data["is_trained"]
        self._log(f"Yüklendi: {path}")
