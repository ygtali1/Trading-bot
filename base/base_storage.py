from abc import ABC, abstractmethod
from typing import Any, List, Optional


class BaseStorage(ABC):
    """
    DB ve ModelStore buradan türer.
    DecisionEngine hangi storage kullandığını bilmek zorunda kalmaz.
    """

    def __init__(self, path: str):
        # Veritabanı veya dosya yolu
        self._path = path

    @abstractmethod
    def save(self, data: Any):
        """
        Veriyi kaydet.
        DB → SQLite'a satır ekler
        ModelStore → modeli dosyaya yazar
        """
        pass

    @abstractmethod
    def load(self, key: str) -> Optional[Any]:
        """
        Veriyi yükle.
        DB → sorgu sonucu döndürür
        ModelStore → modeli diskten okur
        """
        pass

    @abstractmethod
    def list(self) -> List:
        """
        Kayıtlı verileri listele.
        DB → tüm işlemleri döndürür
        ModelStore → kayıtlı model versiyonlarını döndürür
        """
        pass

    def _log(self, msg: str):
        print(f"[{self.__class__.__name__}] {msg}")

    def get_path(self) -> str:
        return self._path