from datetime import datetime
from typing import Optional, Dict

from base.base_model import BaseModel
from data.binance_live import BinanceLive
from data.binance_trader import BinanceTrader
from features.technical import TechnicalFeatures
from features.labeler import Labeler
from features.sentiment import SentimentFeatures
from storage.db import DBStorage

BUY  =  1
HOLD =  0
SELL = -1
_LABELS = {BUY: "BUY", HOLD: "HOLD", SELL: "SELL"}


class DecisionEngine:
    """
    Botun beyni — model + sentiment → AL / BEKLE / SAT.

    signal_mode:
    - "both"  → ikisi de aynı yönü göstermeli
    - "any"   → birisi yeterli
    - "model" → sadece model
    """

    def __init__(
        self,
        model: BaseModel,
        live_client: BinanceLive,
        trader: BinanceTrader,
        sentiment: SentimentFeatures,
        db: DBStorage,
        risk_manager=None,
        coin: str = "BTC/USDT",
        signal_mode: str = "both",
        trade_amount_usdt: float = 100.0,
    ):
        self._model = model
        self._live = live_client
        self._trader = trader
        self._sentiment = sentiment
        self._db = db
        self._risk = risk_manager
        self._coin = coin
        self._signal_mode = signal_mode
        self._trade_amount = trade_amount_usdt
        self._coin_name = self._to_coin_name(coin)
        self._labeler = Labeler()

    def run(self) -> Dict:
        """Tek karar döngüsü."""
        self._log("─" * 50)
        self._log(f"Döngü: {datetime.utcnow().isoformat()}")

        # 1. Veri
        df = self._live.get_latest_ohlcv(limit=300)
        if df is None or df.empty:
            self._log("❌ OHLCV verisi yok, HOLD.")
            return self._result(HOLD, 0, 0, 0.0, None)

        # 2. Özellikler
        features_df = TechnicalFeatures(df).calculate()
        feature_cols = self._labeler.get_feature_columns(features_df)
        X = features_df[feature_cols]

        # 3. Model tahmini
        model_signal = self._safe_predict(X)

        # 4. Sentiment
        sentiment_result = self._safe_sentiment()
        sentiment_signal = sentiment_result.get("combined_score", 0)

        # 5. Risk kontrolü
        price = self._live.get_price() or 0.0
        if self._risk and not self._risk.can_trade(self._coin, price):
            self._log("⛔ Risk yöneticisi işlemi reddetti.")
            return self._result(HOLD, model_signal, sentiment_signal, price, None)

        # 6. Nihai karar
        final = self._decide(model_signal, sentiment_signal)

        # 7. İşlem
        order_id = self._execute(final, price)

        # 8. Kaydet
        self._db.save({
            "coin": self._coin,
            "action": _LABELS[final],
            "model_signal": model_signal,
            "sentiment": sentiment_signal,
            "final_signal": final,
            "price": price,
            "amount_usdt": self._trade_amount if final != HOLD else 0.0,
            "order_id": order_id or "",
            "note": sentiment_result.get("fear_greed_label", ""),
        })

        self._log(
            f"Karar: {_LABELS[final]} | Model={model_signal:+d} "
            f"Sentiment={sentiment_signal:+d} | ${price:,.2f}"
        )
        return self._result(final, model_signal, sentiment_signal, price, order_id)

    def _decide(self, model: int, sentiment: int) -> int:
        if self._signal_mode == "model":
            return model
        if self._signal_mode == "any":
            total = model + sentiment
            if total >= 1:  return BUY
            if total <= -1: return SELL
            return HOLD
        # "both"
        if model == BUY  and sentiment >= 0: return BUY
        if model == SELL and sentiment <= 0: return SELL
        return HOLD

    def _safe_predict(self, X) -> int:
        try:
            return self._model.predict(X)
        except Exception as e:
            self._log(f"❌ Model hatası: {e}")
            return HOLD

    def _safe_sentiment(self) -> dict:
        try:
            return self._sentiment.calculate(self._coin_name)
        except Exception as e:
            self._log(f"❌ Sentiment hatası: {e}")
            return {"combined_score": 0, "fear_greed_label": "Neutral"}

    def _execute(self, signal: int, price: float) -> Optional[str]:
        if signal == HOLD:
            self._log("BEKLE — işlem yok.")
            return None
        try:
            if signal == BUY:
                order = self._trader.buy(self._coin, self._trade_amount)
            else:
                balance = self._trader.get_balance()
                symbol = self._coin.split("/")[0]
                amount = balance.get(symbol, 0)
                if amount <= 0:
                    self._log(f"SAT sinyali ama {symbol} bakiyesi 0.")
                    return None
                order = self._trader.sell(self._coin, amount)
            return str(order.get("id", "")) if order else None
        except Exception as e:
            self._log(f"❌ İşlem hatası: {e}")
            return None

    def _result(self, final, model, sentiment, price, order_id) -> dict:
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "coin": self._coin,
            "action": _LABELS[final],
            "final_signal": final,
            "model_signal": model,
            "sentiment_signal": sentiment,
            "price": price,
            "order_id": order_id,
        }

    @staticmethod
    def _to_coin_name(coin: str) -> str:
        mapping = {"BTC": "bitcoin", "ETH": "ethereum", "BNB": "bnb", "SOL": "solana", "XRP": "xrp"}
        return mapping.get(coin.split("/")[0].upper(), coin.split("/")[0].lower())

    def _log(self, msg: str):
        print(f"[DecisionEngine] {msg}")
