import pandas as pd
import numpy as np


class Labeler:
    """
    Geçmiş veriye al/sat/bekle etiketi yapıştırır.
    Modelin öğreneceği cevapları üretir.

    Nasıl çalışır:
    Her nokta için N saat sonrasına bak.
    Fiyat %X yükseldiyse → AL (1)
    Fiyat %X düştüyse    → SAT (-1)
    Arada kaldıysa       → BEKLE (0)
    """

    def __init__(self, period: int = 24, threshold: float = 0.02):
        # Kaç saat sonrasına bakılacak
        # 24 → 24 saat sonraki fiyata bak
        self._period = period

        # Kaç yüzde değişim al/sat sayılır
        # 0.02 → %2 yükseliş AL, %2 düşüş SAT
        self._threshold = threshold

    def label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        DataFrame'e etiket kolonu ekle.
        Args:
            df: TechnicalFeatures'dan gelen DataFrame
        Returns:
            DataFrame: etiket kolonu eklenmiş hali
        """
        print(f"[Labeler] Etiketleniyor... period={self._period}, threshold={self._threshold}")

        df = df.copy()
        df["label"] = self._compute_labels(df)

        # Etiket dağılımını göster
        self._print_distribution(df)

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """
        Model için kullanılacak kolon isimlerini döndür.
        label ve ham OHLCV kolonlarını çıkarır.
        Returns:
            list: Feature kolon isimleri
        """
        # Bunları modele verme
        exclude = [
            "label",
            "open", "high", "low", "close", "volume"
        ]
        return [col for col in df.columns if col not in exclude]

    def get_X_y(self, df: pd.DataFrame):
        """
        Modele girecek X ve y'yi ayır.
        Returns:
            X: Feature matrix
            y: Etiket serisi (-1, 0, 1)
        """
        feature_cols = self.get_feature_columns(df)
        X = df[feature_cols]
        y = df["label"]
        return X, y

    # ─── Private Methodlar ───────────────────────────────────

    def _compute_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Her satır için etiketi hesapla.
        N saat sonrasındaki fiyata bakarak karar ver.
        """
        labels = []
        close_prices = df["close"].values

        for i in range(len(close_prices)):

            # Son N satırda gelecek fiyat yok → BEKLE
            if i + self._period >= len(close_prices):
                labels.append(0)
                continue

            simdi = close_prices[i]
            gelecek = close_prices[i + self._period]

            # Yüzde değişim hesapla
            degisim = (gelecek - simdi) / simdi

            if degisim > self._threshold:
                # %2'den fazla yükseldi → AL
                labels.append(1)
            elif degisim < -self._threshold:
                # %2'den fazla düştü → SAT
                labels.append(-1)
            else:
                # Arada kaldı → BEKLE
                labels.append(0)

        return pd.Series(labels, index=df.index)

    def _print_distribution(self, df: pd.DataFrame):
        """
        Etiket dağılımını ekrana yaz.
        Dengesiz veri varsa uyar.
        """
        counts = df["label"].value_counts()
        total = len(df)

        al = counts.get(1, 0)
        bekle = counts.get(0, 0)
        sat = counts.get(-1, 0)

        print(f"[Labeler] Etiket dağılımı:")
        print(f"  AL    (1)  → {al:4d} ({al / total * 100:.1f}%)")
        print(f"  BEKLE (0)  → {bekle:4d} ({bekle / total * 100:.1f}%)")
        print(f"  SAT   (-1) → {sat:4d} ({sat / total * 100:.1f}%)")

        # Dengesiz veri uyarısı
        # Bekle çok fazlaysa model hep bekle diyebilir
        if bekle / total > 0.7:
            print(f"[Labeler] ⚠️  BEKLE çok fazla ({bekle / total * 100:.1f}%). "
                  f"threshold'u düşürmeyi dene.")