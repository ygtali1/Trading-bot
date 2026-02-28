import pandas as pd
import ta


class TechnicalFeatures:
    """
    Ham fiyat verisinden teknik indikatörler hesaplar.
    RSI, MACD, Bollinger Bands, Hareketli Ortalamalar vs.
    Model bu indikatörleri girdi olarak kullanır.
    """

    def __init__(self, df: pd.DataFrame):
        # Ham OHLCV verisi — BinanceHistorical'dan gelir
        self._df = df.copy()

    def calculate(self) -> pd.DataFrame:
        """
        Tüm indikatörleri hesapla ve DataFrame'e ekle.
        Returns:
            DataFrame: Orijinal veri + tüm indikatörler
        """
        print("[TechnicalFeatures] İndikatörler hesaplanıyor...")

        self._add_rsi()
        self._add_macd()
        self._add_bollinger()
        self._add_ma()
        self._add_volume_features()
        self._add_price_features()

        # Hesaplama sonucu oluşan NaN satırları sil
        # Örn: 200 günlük MA için ilk 200 satır NaN olur
        self._df.dropna(inplace=True)

        print(f"[TechnicalFeatures] Tamamlandı. Shape: {self._df.shape}")
        return self._df

    # ─── Private Methodlar ───────────────────────────────────

    def _add_rsi(self):
        """
        RSI — Relative Strength Index (Göreceli Güç Endeksi)
        0-100 arası değer.
        30 altı → aşırı satım (al sinyali)
        70 üstü → aşırı alım (sat sinyali)
        """
        self._df["rsi"] = ta.momentum.RSIIndicator(
            close=self._df["close"],
            window=14  # Standart 14 periyot
        ).rsi()

    def _add_macd(self):
        """
        MACD — Moving Average Convergence Divergence
        Trend takip indikatörü.
        macd_line > signal_line → yükseliş trendi
        macd_line < signal_line → düşüş trendi
        """
        macd = ta.trend.MACD(
            close=self._df["close"],
            window_slow=26,   # Yavaş EMA
            window_fast=12,   # Hızlı EMA
            window_sign=9     # Sinyal çizgisi
        )
        self._df["macd"] = macd.macd()
        self._df["macd_signal"] = macd.macd_signal()

        # İkisi arasındaki fark — histogram
        # Pozitif → momentum yukarı
        # Negatif → momentum aşağı
        self._df["macd_diff"] = macd.macd_diff()

    def _add_bollinger(self):
        """
        Bollinger Bands — Volatilite indikatörü.
        Fiyat üst banda yaklaşırsa → aşırı alım
        Fiyat alt banda yaklaşırsa → aşırı satım
        """
        bb = ta.volatility.BollingerBands(
            close=self._df["close"],
            window=20,      # 20 periyotluk ortalama
            window_dev=2    # 2 standart sapma
        )
        self._df["bb_upper"] = bb.bollinger_hband()   # Üst bant
        self._df["bb_middle"] = bb.bollinger_mavg()   # Orta bant
        self._df["bb_lower"] = bb.bollinger_lband()   # Alt bant

        # Fiyatın bantlar içindeki yüzdesel konumu
        # 0 → alt bantta, 1 → üst bantta
        self._df["bb_pct"] = bb.bollinger_pband()

    def _add_ma(self):
        """
        Hareketli Ortalamalar — Trend yönü için.
        MA50 > MA200 → Golden Cross → yükseliş trendi
        MA50 < MA200 → Death Cross → düşüş trendi
        """
        # Kısa vadeli
        self._df["ma_20"] = self._df["close"].rolling(window=20).mean()
        self._df["ma_50"] = self._df["close"].rolling(window=50).mean()

        # Uzun vadeli
        self._df["ma_200"] = self._df["close"].rolling(window=200).mean()

        # MA50 ve MA200 arasındaki fark — trend gücü
        self._df["ma_cross"] = self._df["ma_50"] - self._df["ma_200"]

    def _add_volume_features(self):
        """
        Hacim bazlı özellikler.
        Yüksek hacim → hareket güçlü
        Düşük hacim → hareket zayıf, sahte olabilir
        """
        # Hacim değişim oranı
        self._df["volume_change"] = self._df["volume"].pct_change()

        # Hacim hareketli ortalaması
        self._df["volume_ma"] = self._df["volume"].rolling(window=20).mean()

        # Anlık hacim ortalamanın kaç katı
        # 2.0 → hacim ortalamanın 2 katı, güçlü hareket
        self._df["volume_ratio"] = self._df["volume"] / self._df["volume_ma"]

    def _add_price_features(self):
        """
        Fiyat bazlı özellikler.
        """
        # Saatlik fiyat değişim yüzdesi
        self._df["price_change"] = self._df["close"].pct_change()

        # Son 24 saatlik değişim
        self._df["price_change_24h"] = self._df["close"].pct_change(periods=24)

        # Mum gövdesi büyüklüğü — güçlü mum mu zayıf mum mu
        self._df["candle_body"] = abs(self._df["close"] - self._df["open"])

        # Üst fitil — yukarı baskı
        self._df["upper_wick"] = self._df["high"] - self._df[["close", "open"]].max(axis=1)

        # Alt fitil — aşağı baskı
        self._df["lower_wick"] = self._df[["close", "open"]].min(axis=1) - self._df["low"]