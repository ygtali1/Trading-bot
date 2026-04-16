import os
import numpy as np
import pandas as pd
from typing import Union
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from base.base_model import BaseModel


class _LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2, output_size=3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


class LSTMModel(BaseModel):
    """
    PyTorch LSTM modeli — zaman serisi tabanlı tahmin.
    Her tahmin için geçmiş seq_len mumunu kullanır.
    Çıktı: -1 (SAT), 0 (BEKLE), 1 (AL)
    """

    _LABEL_MAP = {-1: 0, 0: 1, 1: 2}
    _REVERSE_MAP = {0: -1, 1: 0, 2: 1}

    def __init__(self, seq_len=60, hidden_size=128, num_layers=2, dropout=0.2,
                 epochs=30, batch_size=64, learning_rate=0.001):
        super().__init__()
        self._seq_len = seq_len
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._dropout = dropout
        self._epochs = epochs
        self._batch_size = batch_size
        self._lr = learning_rate
        self._net = None
        self._scaler = StandardScaler()
        self._feature_names = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]):
        if isinstance(X, pd.DataFrame):
            self._feature_names = list(X.columns)
            X = X.values
        y = np.array(y)
        self._log(f"Eğitim başlıyor... X={X.shape}, device={self._device}")

        X_scaled = self._scaler.fit_transform(X)
        X_seq, y_seq = self._make_sequences(X_scaled, y)
        self._log(f"Sekanslar: {X_seq.shape}")

        self._net = _LSTMNet(
            input_size=X_seq.shape[2], hidden_size=self._hidden_size,
            num_layers=self._num_layers, dropout=self._dropout,
        ).to(self._device)

        y_encoded = np.array([self._LABEL_MAP[int(v)] for v in y_seq])
        dataset = TensorDataset(
            torch.FloatTensor(X_seq).to(self._device),
            torch.LongTensor(y_encoded).to(self._device),
        )
        loader = DataLoader(dataset, batch_size=self._batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self._lr)
        criterion = nn.CrossEntropyLoss()

        self._net.train()
        for epoch in range(self._epochs):
            total_loss = sum(
                (optimizer.zero_grad(), loss := criterion(self._net(xb), yb),
                 loss.backward(), optimizer.step(), loss.item())[-1]
                for xb, yb in loader
            )
            if (epoch + 1) % 5 == 0 or epoch == 0:
                self._log(f"Epoch {epoch+1}/{self._epochs} — Loss: {total_loss/len(loader):.4f}")

        self._is_trained = True
        self._log("Eğitim tamamlandı.")

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> int:
        self._check_trained()
        if isinstance(X, pd.DataFrame):
            X = X.values
        window = X[-self._seq_len:]
        if len(window) < self._seq_len:
            self._log(f"⚠️ Yeterli veri yok ({len(window)} < {self._seq_len}), BEKLE.")
            return 0
        window_scaled = self._scaler.transform(window)
        x_tensor = torch.FloatTensor(window_scaled).unsqueeze(0).to(self._device)
        self._net.eval()
        with torch.no_grad():
            pred = int(torch.argmax(self._net(x_tensor), dim=1).item())
        return self._REVERSE_MAP[pred]

    def evaluate(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> dict:
        self._check_trained()
        if isinstance(X, pd.DataFrame):
            X = X.values
        y = np.array(y)
        X_scaled = self._scaler.transform(X)
        X_seq, y_seq = self._make_sequences(X_scaled, y)
        x_tensor = torch.FloatTensor(X_seq).to(self._device)
        self._net.eval()
        with torch.no_grad():
            preds_enc = torch.argmax(self._net(x_tensor), dim=1).cpu().numpy()
        preds = np.array([self._REVERSE_MAP[int(p)] for p in preds_enc])
        accuracy = (preds == y_seq).mean()
        self._log(f"Test doğruluğu: {accuracy:.3f}")
        print(classification_report(y_seq, preds, labels=[-1, 0, 1], target_names=["SAT", "BEKLE", "AL"]))
        return {"accuracy": float(accuracy)}

    def save(self, path: str):
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "net_state": self._net.state_dict(),
            "net_config": {"input_size": self._net.lstm.input_size, "hidden_size": self._hidden_size,
                           "num_layers": self._num_layers, "dropout": self._dropout},
            "scaler": self._scaler, "feature_names": self._feature_names,
            "seq_len": self._seq_len, "is_trained": self._is_trained,
        }, path)
        self._log(f"Kaydedildi: {path}")

    def load(self, path: str):
        data = torch.load(path, map_location=self._device)
        self._net = _LSTMNet(**data["net_config"]).to(self._device)
        self._net.load_state_dict(data["net_state"])
        self._scaler = data["scaler"]
        self._feature_names = data["feature_names"]
        self._seq_len = data["seq_len"]
        self._is_trained = data["is_trained"]
        self._log(f"Yüklendi: {path}")

    def _make_sequences(self, X: np.ndarray, y: np.ndarray):
        X_seq, y_seq = [], []
        for i in range(self._seq_len, len(X)):
            X_seq.append(X[i - self._seq_len:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)
