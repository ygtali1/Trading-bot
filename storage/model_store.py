import os
import json
from datetime import datetime
from typing import Any, List, Optional
from base.base_storage import BaseStorage


class ModelStore(BaseStorage):
    """
    Eğitilmiş model versiyonlarını yönetir.
    Metadata (tarih, doğruluk, coin) JSON'da tutulur.

    Dizin yapısı:
    data/models/
    ├── xgboost_20240115_1230.joblib
    ├── lstm_20240115_1400.pt
    └── metadata.json
    """

    def __init__(self, model_dir: str = "data/models"):
        super().__init__(model_dir)
        os.makedirs(model_dir, exist_ok=True)
        self._meta_path = os.path.join(model_dir, "metadata.json")
        self._metadata = self._load_metadata()

    def save(self, data: Any):
        """
        Modeli kaydet.
        data: {"model": BaseModel, "name": str, "accuracy": float, "coin": str, "note": str}
        """
        model    = data["model"]
        name     = data["name"]
        accuracy = data.get("accuracy", 0.0)
        coin     = data.get("coin", "BTC/USDT")
        note     = data.get("note", "")

        ext      = ".pt" if "lstm" in name.lower() else ".joblib"
        filename = f"{name}{ext}"
        filepath = os.path.join(self._path, filename)

        model.save(filepath)

        self._metadata[name] = {
            "file": filename,
            "saved_at": datetime.utcnow().isoformat(),
            "accuracy": accuracy,
            "coin": coin,
            "note": note,
        }
        self._save_metadata()
        self._log(f"Kaydedildi: {name} (accuracy={accuracy:.3f})")

    def load(self, key: str) -> Optional[str]:
        """Model dosyasının tam yolunu döndür. 'latest_xgboost' desteklenir."""
        if key.startswith("latest_"):
            return self._get_latest_path(key.replace("latest_", ""))
        if key not in self._metadata:
            self._log(f"❌ Bulunamadı: {key}")
            return None
        return os.path.join(self._path, self._metadata[key]["file"])

    def list(self) -> List[dict]:
        result = [
            {"name": name, **meta}
            for name, meta in self._metadata.items()
        ]
        return sorted(result, key=lambda x: x["saved_at"], reverse=True)

    def get_best(self, model_type: str = "xgboost") -> Optional[str]:
        """En yüksek doğruluklu modelin yolunu döndür."""
        candidates = [
            (name, meta) for name, meta in self._metadata.items()
            if model_type.lower() in name.lower()
        ]
        if not candidates:
            return None
        best_name, _ = max(candidates, key=lambda x: x[1].get("accuracy", 0))
        return os.path.join(self._path, self._metadata[best_name]["file"])

    def print_summary(self):
        models = self.list()
        if not models:
            print("[ModelStore] Kayıtlı model yok.")
            return
        print(f"\n{'─'*60}")
        print(f"{'Model':<25} {'Tarih':<22} {'Doğruluk':<10} Coin")
        print(f"{'─'*60}")
        for m in models:
            print(f"{m['name']:<25} {m['saved_at'][:19]:<22} {m['accuracy']:<10.3f} {m['coin']}")
        print(f"{'─'*60}\n")

    def _get_latest_path(self, model_type: str) -> Optional[str]:
        candidates = [
            (name, meta) for name, meta in self._metadata.items()
            if model_type.lower() in name.lower()
        ]
        if not candidates:
            return None
        latest_name, meta = max(candidates, key=lambda x: x[1]["saved_at"])
        return os.path.join(self._path, meta["file"])

    def _load_metadata(self) -> dict:
        if os.path.exists(self._meta_path):
            with open(self._meta_path) as f:
                return json.load(f)
        return {}

    def _save_metadata(self):
        with open(self._meta_path, "w") as f:
            json.dump(self._metadata, f, indent=2)
