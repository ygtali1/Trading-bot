from data.binance_live import BinanceLive

# BinanceLive başlat
live = BinanceLive(coin="BTC/USDT", interval="1h")

# Bağlan
live.connect()

# Son 100 mumu çek
df = live.get_latest_ohlcv(limit=100)

# Kontrol et
print(df.head())
print(df.shape)
