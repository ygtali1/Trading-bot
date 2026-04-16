"""
Eğitim Pipeline

Kullanım:
    python pipeline.py                      # XGBoost, varsayılan ayarlar
    python pipeline.py --model lstm         # LSTM
    python pipeline.py --coin ETH/USDT      # Farklı coin
    python pipeline.py --limit 3000         # Daha az veri

Adımlar:
    1. Binance'den geçmiş OHLCV verisi çek
    2. Teknik indikatörler hesapla
    3. AL/SAT/BEKLE etiketleri oluştur
    4. Eğitim / test olarak böl
    5. Modeli eğit
    6. Test setini değerlendir
    7. ModelStore'a kaydet
"""

import argparse
import sys
from datetime import datetime

from config import BotConfig
from data.binance_historical import BinanceHistorical
from features.models.dataset import Dataset
from features.models.xgboost_model import XGBoostModel
from features.models.lstm_model import LSTMModel
from storage.model_store import ModelStore


def parse_args():
    p = argparse.ArgumentParser(description="Kripto Bot — Model Eğitimi")
    p.add_argument("--model",     default=None, help="xgboost | lstm")
    p.add_argument("--coin",      default=None, help="İşlem çifti, örn: BTC/USDT")
    p.add_argument("--interval",  default=None, help="Mum aralığı, örn: 1h")
    p.add_argument("--limit",     type=int, default=None, help="Kaç mum çekilecek")
    p.add_argument("--period",    type=int, default=None, help="Etiket periyodu (saat)")
    p.add_argument("--threshold", type=float, default=None, help="Etiket eşiği, örn: 0.02")
    return p.parse_args()


def build_model(model_type: str, cfg: BotConfig):
    if model_type == "lstm":
        return LSTMModel(
            seq_len=cfg.lstm_seq_len,
            hidden_size=cfg.lstm_hidden_size,
            num_layers=cfg.lstm_num_layers,
            dropout=cfg.lstm_dropout,
            epochs=cfg.lstm_epochs,
            batch_size=cfg.lstm_batch_size,
        )
    return XGBoostModel(
        n_estimators=cfg.xgb_n_estimators,
        max_depth=cfg.xgb_max_depth,
        learning_rate=cfg.xgb_learning_rate,
    )


def main():
    args = parse_args()
    cfg  = BotConfig()

    model_type = args.model     or cfg.model_type
    coin       = args.coin      or cfg.coin
    interval   = args.interval  or cfg.interval
    limit      = args.limit     or cfg.historical_limit
    period     = args.period    or cfg.label_period
    threshold  = args.threshold or cfg.label_threshold

    print(f"\n{'='*55}")
    print(f"  KRİPTO BOT — EĞİTİM")
    print(f"{'='*55}")
    print(f"  Model    : {model_type}")
    print(f"  Coin     : {coin} ({interval})")
    print(f"  Veri     : {limit} mum")
    print(f"  Etiket   : {period}h sonrası | eşik=%{threshold*100:.0f}")
    print(f"{'='*55}\n")

    # ── 1. Veri ──────────────────────────────────────────────
    print("[1/5] Binance'den veri çekiliyor...")
    hist   = BinanceHistorical(coin=coin, interval=interval, limit=limit)
    df_raw = hist.fetch()
    print(f"      {len(df_raw)} mum alındı.\n")

    # ── 2-4. Dataset (özellik + etiket + böl) ────────────────
    print("[2/5] Özellikler ve etiketler hazırlanıyor...")
    ds = Dataset(
        df_raw,
        label_period=period,
        label_threshold=threshold,
        train_ratio=cfg.train_ratio,
    )
    X_train, X_test, y_train, y_test = ds.build()
    print(f"      Eğitim: {len(X_train)}, Test: {len(X_test)}\n")

    # ── 5. Model ─────────────────────────────────────────────
    print("[3/5] Model oluşturuluyor...")
    model = build_model(model_type, cfg)

    print("[4/5] Eğitim başlıyor...")
    model.train(X_train, y_train)

    # ── 6. Değerlendirme ─────────────────────────────────────
    print("\n[5/5] Test seti değerlendiriliyor...")
    results  = model.evaluate(X_test, y_test)
    accuracy = results["accuracy"]

    # ── 7. Kaydet ────────────────────────────────────────────
    store   = ModelStore(model_dir=cfg.model_dir)
    version = datetime.utcnow().strftime("%Y%m%d_%H%M")
    name    = f"{model_type}_v{version}"

    store.save({
        "model":    model,
        "name":     name,
        "accuracy": accuracy,
        "coin":     coin,
        "note":     f"limit={limit}, period={period}h, threshold={threshold}",
    })

    print(f"\n✅ Model kaydedildi: {name} (accuracy={accuracy:.3f})")
    store.print_summary()

    # Özellik önemi (sadece XGBoost)
    if model_type == "xgboost":
        print("\n─── Özellik Önemi (Top 10) ───────────────────────")
        for feat, score in list(model.feature_importance().items())[:10]:
            bar = "█" * int(score * 100)
            print(f"  {feat:<25} {bar} {score:.4f}")


if __name__ == "__main__":
    main()
