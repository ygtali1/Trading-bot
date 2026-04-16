import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class BotConfig:
    # ─── Binance ──────────────────────────────────────────────
    binance_api_key: str = field(default_factory=lambda: os.getenv("BINANCE_API_KEY", ""))
    binance_api_secret: str = field(default_factory=lambda: os.getenv("BINANCE_API_SECRET", ""))
    testnet: bool = field(default_factory=lambda: os.getenv("TESTNET", "true").lower() == "true")

    # ─── İşlem çifti ──────────────────────────────────────────
    coin: str = field(default_factory=lambda: os.getenv("COIN", "BTC/USDT"))
    interval: str = field(default_factory=lambda: os.getenv("INTERVAL", "1h"))

    # ─── LLM ──────────────────────────────────────────────────
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama3-8b-8192"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3"))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    llm_temperature: float = 0.1

    # ─── ML Modeli ────────────────────────────────────────────
    model_type: str = field(default_factory=lambda: os.getenv("MODEL_TYPE", "xgboost"))
    historical_limit: int = 5000
    train_ratio: float = 0.8
    label_period: int = 24
    label_threshold: float = 0.02

    # LSTM
    lstm_seq_len: int = 60
    lstm_epochs: int = 30
    lstm_batch_size: int = 64
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2

    # XGBoost
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05

    # ─── Storage ──────────────────────────────────────────────
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "data/trades.db"))
    model_dir: str = field(default_factory=lambda: os.getenv("MODEL_DIR", "data/models"))

    # ─── Bot döngüsü ──────────────────────────────────────────
    loop_interval: int = field(default_factory=lambda: int(os.getenv("LOOP_INTERVAL", "3600")))
    signal_mode: str = field(default_factory=lambda: os.getenv("SIGNAL_MODE", "both"))
    trade_amount_usdt: float = field(
        default_factory=lambda: float(os.getenv("TRADE_AMOUNT_USDT", "100"))
    )

    # ─── Risk yönetimi ────────────────────────────────────────
    max_daily_trades: int = field(default_factory=lambda: int(os.getenv("MAX_DAILY_TRADES", "5")))
    stop_loss_pct: float = field(default_factory=lambda: float(os.getenv("STOP_LOSS_PCT", "0.03")))
    take_profit_pct: float = field(default_factory=lambda: float(os.getenv("TAKE_PROFIT_PCT", "0.05")))

    def validate(self):
        errors = []
        if not self.binance_api_key:
            errors.append("BINANCE_API_KEY eksik")
        if not self.binance_api_secret:
            errors.append("BINANCE_API_SECRET eksik")
        if self.llm_provider == "groq" and not self.groq_api_key:
            errors.append("GROQ_API_KEY eksik")
        if self.model_type not in ("xgboost", "lstm"):
            errors.append(f"MODEL_TYPE geçersiz: {self.model_type}")
        if errors:
            raise ValueError("Config hataları:\n" + "\n".join(f"  - {e}" for e in errors))
        return self

    def __repr__(self):
        return (
            f"BotConfig(coin={self.coin}, interval={self.interval}, "
            f"llm={self.llm_provider}, model={self.model_type}, testnet={self.testnet})"
        )


config = BotConfig()
