import requests
from base.base_llm import BaseLLMClient


class OllamaClient(BaseLLMClient):
    """
    Yerel Ollama sunucusuna istek atar.
    İnternet bağlantısı gerekmez, tamamen offline çalışır.
    Önce: ollama pull llama3 && ollama serve
    """

    def __init__(self, model: str = "llama3", temperature: float = 0.1, host: str = "http://localhost:11434"):
        super().__init__(model=model, temperature=temperature)
        self._host = host.rstrip("/")
        self._api_url = f"{self._host}/api/generate"

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self._temperature, "num_predict": 256},
        }
        try:
            response = requests.post(self._api_url, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json().get("response", "").strip()
            self._log(f"Yanıt alındı ({len(result)} karakter)")
            return result
        except requests.exceptions.ConnectionError:
            self._log("❌ Ollama sunucusuna bağlanılamadı. 'ollama serve' çalışıyor mu?")
            return ""
        except Exception as e:
            self._log(f"❌ Hata: {e}")
            return ""

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self._host}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False
