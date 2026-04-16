from groq import Groq
from base.base_llm import BaseLLMClient


class GroqClient(BaseLLMClient):
    """
    Groq API üzerinden hızlı LLM inference.
    Llama3, Mixtral gibi açık modelleri bulut üzerinde çalıştırır.
    Ücretsiz tier: dakikada 30 istek.
    """

    def __init__(self, api_key: str, model: str = "llama3-8b-8192", temperature: float = 0.1):
        super().__init__(model=model, temperature=temperature)
        self._client = Groq(api_key=api_key)

    def complete(self, prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._temperature,
                max_tokens=256,
            )
            result = response.choices[0].message.content.strip()
            self._log(f"Yanıt alındı ({len(result)} karakter)")
            return result
        except Exception as e:
            self._log(f"❌ API hatası: {e}")
            return ""
