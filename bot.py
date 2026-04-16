"""
Ana Bot Döngüsü

Kullanım:
    python bot.py               # Sürekli döngü
    python bot.py --dry-run     # İşlem göndermeden test et
    python bot.py --once        # Tek karar üret, çık

Ön koşullar:
    1. .env dosyasını doldur
    2. python pipeline.py       # Modeli eğit
    3. python bot.py            # Botu başlat
"""

import argparse
import signal
import time
from datetime import datetime

from config import BotConfig
from data.binance_live import BinanceLive
from data.binance_trader import BinanceTrader
from data.news_client import NewsClient
from data.fear_greed import FearGreedClient
from features.sentiment import SentimentFeatures
from features.models.xgboost_model import XGBoostModel
from features.models.lstm_model import LSTMModel
from rag.retriever import SentimentRetriever
from storage.db import DBStorage
from storage.model_store import ModelStore
from engine.decision import DecisionEngine
from engine.risk import RiskManager


def parse_args():
    p = argparse.ArgumentParser(description="Kripto Trading Bot")
    p.add_argument("--dry-run", action="store_true", help="İşlem gönderme")
    p.add_argument("--once",    action="store_true", help="Tek döngü çalıştır")
    p.add_argument("--model",   default=None,        help="Model dosyası yolu")
    return p.parse_args()


def build_llm(cfg: BotConfig):
    if cfg.llm_provider == "ollama":
        from rag.llm.ollama_client import OllamaClient
        client = OllamaClient(model=cfg.ollama_model, temperature=cfg.llm_temperature, host=cfg.ollama_host)
        if client.is_available():
            return client
        print("[Bot] ⚠️  Ollama bulunamadı, Groq'a geçiliyor.")
    from rag.llm.groq_client import GroqClient
    if not cfg.groq_api_key:
        raise ValueError("GROQ_API_KEY eksik. .env dosyasını kontrol et.")
    return GroqClient(api_key=cfg.groq_api_key, model=cfg.groq_model, temperature=cfg.llm_temperature)


def load_model(cfg: BotConfig, path: str = None):
    store = ModelStore(model_dir=cfg.model_dir)
    model_path = path or store.get_best(cfg.model_type)
    if not model_path:
        raise FileNotFoundError("Eğitilmiş model yok. Önce: python pipeline.py")
    model = LSTMModel() if cfg.model_type == "lstm" else XGBoostModel()
    model.load(model_path)
    print(f"[Bot] Model yüklendi: {model_path}")
    return model


class _DryRunTrader:
    """İşlem göndermeden simüle eden sahte trader."""
    def connect(self): pass
    def buy(self, coin, usdt_amount):
        print(f"[DryRun] AL simülasyonu: {coin} ${usdt_amount}")
        return {"id": "dry_buy"}
    def sell(self, coin, coin_amount):
        print(f"[DryRun] SAT simülasyonu: {coin} {coin_amount}")
        return {"id": "dry_sell"}
    def get_balance(self): return {"USDT": 1000.0, "BTC": 0.01}
    def cancel_order(self, *a): return True
    def fetch(self): return self.get_balance()
    def _log(self, msg): print(f"[DryRunTrader] {msg}")


class Bot:
    def __init__(self, cfg: BotConfig, dry_run: bool = False, model_path: str = None):
        self._cfg     = cfg
        self._dry_run = dry_run
        self._running = False

        print(f"\n{'='*55}")
        print(f"  KRİPTO TRADING BOT")
        print(f"{'='*55}")
        print(f"  Coin       : {cfg.coin} ({cfg.interval})")
        print(f"  Model      : {cfg.model_type}")
        print(f"  LLM        : {cfg.llm_provider}")
        print(f"  Sinyal modu: {cfg.signal_mode}")
        print(f"  Testnet    : {cfg.testnet}")
        print(f"  Dry-run    : {dry_run}")
        print(f"  Döngü      : her {cfg.loop_interval // 60} dakika")
        print(f"{'='*55}\n")

        print("[Bot] Bileşenler başlatılıyor...")

        # Canlı veri
        self._live = BinanceLive(coin=cfg.coin, interval=cfg.interval)
        self._live.connect()

        # Trader
        if dry_run:
            self._trader = _DryRunTrader()
        else:
            self._trader = BinanceTrader(
                api_key=cfg.binance_api_key,
                api_secret=cfg.binance_api_secret,
                coin=cfg.coin,
                testnet=cfg.testnet,
            )
            self._trader.connect()

        # DB + Risk
        db   = DBStorage(path=cfg.db_path)
        risk = RiskManager(
            db=db,
            max_daily_trades=cfg.max_daily_trades,
            stop_loss_pct=cfg.stop_loss_pct,
            take_profit_pct=cfg.take_profit_pct,
        )

        # LLM + Sentiment
        llm       = build_llm(cfg)
        news      = NewsClient()
        fear_greed = FearGreedClient()
        retriever  = SentimentRetriever(news_client=news, llm_client=llm)
        sentiment  = SentimentFeatures(retriever=retriever, fear_greed_client=fear_greed)

        # Model
        model = load_model(cfg, model_path)

        # Engine
        self._engine = DecisionEngine(
            model=model,
            live_client=self._live,
            trader=self._trader,
            sentiment=sentiment,
            db=db,
            risk_manager=risk,
            coin=cfg.coin,
            signal_mode=cfg.signal_mode,
            trade_amount_usdt=cfg.trade_amount_usdt,
        )

        print("[Bot] Hazır.\n")

    def run_once(self) -> dict:
        return self._engine.run()

    def run_loop(self):
        self._running = True
        signal.signal(signal.SIGINT,  self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)
        print("[Bot] Döngü başladı. Durdurmak için Ctrl+C.\n")

        while self._running:
            try:
                result = self._engine.run()
                icons  = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}
                action = result.get("action", "?")
                price  = result.get("price", 0)
                print(
                    f"[Bot] {icons.get(action,'?')} {action} | "
                    f"${price:,.2f} | "
                    f"Model={result.get('model_signal',0):+d} "
                    f"Sentiment={result.get('sentiment_signal',0):+d}"
                )
            except Exception as e:
                print(f"[Bot] ❌ Döngü hatası: {e}")

            if not self._running:
                break

            wait = self._cfg.loop_interval
            print(f"[Bot] Sonraki döngü {wait // 60} dk sonra...\n")
            time.sleep(wait)

        print("[Bot] Durduruldu.")

    def _shutdown(self, *_):
        print("\n[Bot] Kapatılıyor...")
        self._running = False
        self._live.stop()


def main():
    args = parse_args()
    cfg  = BotConfig()

    if not args.dry_run:
        cfg.validate()

    bot = Bot(cfg=cfg, dry_run=args.dry_run, model_path=args.model)

    if args.once:
        result = bot.run_once()
        print(f"\nSonuç: {result}")
    else:
        bot.run_loop()


if __name__ == "__main__":
    main()
