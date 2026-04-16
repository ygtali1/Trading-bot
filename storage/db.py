import sqlite3
import os
from datetime import datetime
from typing import Any, List, Optional, Dict
from base.base_storage import BaseStorage


class DBStorage(BaseStorage):
    """
    SQLite tabanlı işlem geçmişi.
    Her AL/SAT/BEKLE kararı buraya kaydedilir.
    """

    def __init__(self, path: str = "data/trades.db"):
        super().__init__(path)
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._init_db()

    def save(self, data: Dict[str, Any]):
        """İşlem kaydını ekle."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO trades
                    (timestamp, coin, action, model_signal, sentiment,
                     final_signal, price, amount_usdt, order_id, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.utcnow().isoformat(),
                    data.get("coin", ""),
                    data.get("action", "HOLD"),
                    data.get("model_signal", 0),
                    data.get("sentiment", 0),
                    data.get("final_signal", 0),
                    data.get("price", 0.0),
                    data.get("amount_usdt", 0.0),
                    data.get("order_id", ""),
                    data.get("note", ""),
                ),
            )
        self._log(f"Kayıt: {data.get('action')} @ ${data.get('price', 0):,.2f}")

    def load(self, key: str) -> Optional[List[Dict]]:
        """Tarih ('2024-01-15') veya coin ('BTC/USDT') ile filtrele."""
        with self._connect() as conn:
            if "/" in key:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE coin = ? ORDER BY timestamp DESC", (key,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE timestamp LIKE ? ORDER BY timestamp DESC",
                    (f"{key}%",),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades ORDER BY timestamp DESC LIMIT 500"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def last(self, n: int = 10) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades ORDER BY timestamp DESC LIMIT ?", (n,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def stats(self) -> Dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
            buys  = conn.execute("SELECT COUNT(*) FROM trades WHERE action='BUY'").fetchone()[0]
            sells = conn.execute("SELECT COUNT(*) FROM trades WHERE action='SELL'").fetchone()[0]
            holds = conn.execute("SELECT COUNT(*) FROM trades WHERE action='HOLD'").fetchone()[0]
        return {"total": total, "buy": buys, "sell": sells, "hold": holds}

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp    TEXT    NOT NULL,
                    coin         TEXT    NOT NULL,
                    action       TEXT    NOT NULL,
                    model_signal INTEGER DEFAULT 0,
                    sentiment    INTEGER DEFAULT 0,
                    final_signal INTEGER DEFAULT 0,
                    price        REAL    DEFAULT 0,
                    amount_usdt  REAL    DEFAULT 0,
                    order_id     TEXT    DEFAULT '',
                    note         TEXT    DEFAULT ''
                )
            """)
        self._log(f"DB hazır: {self._path}")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def _row_to_dict(self, row) -> Dict:
        keys = ["id", "timestamp", "coin", "action", "model_signal",
                "sentiment", "final_signal", "price", "amount_usdt", "order_id", "note"]
        return dict(zip(keys, row))
