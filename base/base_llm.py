from abc import ABC, abstractmethod


class BaseLLMClient(ABC):
    """
    GroqClient ve OllamaClient buradan türer.
    DecisionEngine hangi LLM kullandığını bilmek zorunda kalmaz.
    """

    def __init__(self, model: str, temperature: float = 0.1):
        self._model = model
        self._temperature = temperature

    @abstractmethod
    def complete(self, prompt: str) -> str:
        pass

    def _log(self, msg: str):
        print(f"[{self.__class__.__name__}] {msg}")