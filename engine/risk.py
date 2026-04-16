from datetime import datetime, date
from typing import Optional
from storage.db import DBStorage


class RiskManager:
    """
    İşlem yapmadan önce risk kontrolü uygular.

    Kontroller:
    - Günlük maksimum işlem sayısı aşıldı mı?
    - Stop-loss: pozisyon açıkken fiyat çok düştü mü?
    - Take-profit: hedef kâra ulaşıldı mı?
    """

    def __init__(
        self,
        db: DBStorage,
        max_daily_trades: int = 5,
        stop_loss_pct: float = 0.03,
        take_profit_pct: float = 0.05,
    ):
        self._db = db
        self._max_daily = max_daily_trades
        self._stop_loss = stop_loss_pct
        self._take_profit = take_profit_pct

        # Açık pozisyon takibi
        self._entry_price: Optional[float] = None
        self._position: str = "NONE"  # "LONG" | "NONE"

    def can_trade(self, coin: str, current_price: float) -> bool:
        """
        İşlem yapılabilir mi?
        Returns:
            True  → işleme izin ver
            False → engelle
        """
        # Günlük limit kontrolü
        if self._daily_trade_count() >= self._max_daily:
            self._log(f"⛔ Günlük işlem limiti doldu ({self._max_daily}).")
            return False

        # Stop-loss / take-profit kontrolü
        if self._position == "LONG" and self._entry_price:
            change = (current_price - self._entry_price) / self._entry_price

            if change <= -self._stop_loss:
                self._log(f"🔴 Stop-loss tetiklendi! Giriş: ${self._entry_price:,.2f} | "
                          f"Şimdi: ${current_price:,.2f} | Değişim: {change*100:.1f}%")
                return True  # SAT sinyaline izin ver

            if change >= self._take_profit:
                self._log(f"🟢 Take-profit tetiklendi! Giriş: ${self._entry_price:,.2f} | "
                          f"Şimdi: ${current_price:,.2f} | Değişim: {change*100:.1f}%")
                return True  # SAT sinyaline izin ver

        return True

    def on_buy(self, price: float):
        """Alım gerçekleştiğinde çağrılır."""
        self._entry_price = price
        self._position = "LONG"
        self._log(f"Pozisyon açıldı @ ${price:,.2f}")

    def on_sell(self):
        """Satım gerçekleştiğinde çağrılır."""
        if self._entry_price:
            self._log(f"Pozisyon kapatıldı. Giriş: ${self._entry_price:,.2f}")
        self._entry_price = None
        self._position = "NONE"

    def get_position(self) -> str:
        return self._position

    def get_entry_price(self) -> Optional[float]:
        return self._entry_price

    def daily_summary(self) -> dict:
        """Bugünkü işlem özeti."""
        count = self._daily_trade_count()
        return {
            "date": date.today().isoformat(),
            "trade_count": count,
            "remaining": max(0, self._max_daily - count),
            "position": self._position,
            "entry_price": self._entry_price,
        }

    # ─── Private ─────────────────────────────────────────────

    def _daily_trade_count(self) -> int:
        """Bugün kaç gerçek işlem yapıldı (HOLD hariç)."""
        today = date.today().isoformat()
        trades = self._db.load(today)
        if not trades:
            return 0
        return sum(1 for t in trades if t.get("action") in ("BUY", "SELL"))

    def _log(self, msg: str):
        print(f"[RiskManager] {msg}")
