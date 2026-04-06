from abc import ABC, abstractmethod
from typing import AsyncGenerator
from models.consultation import ConsultationData


class LLMProvider(ABC):
    """
    Abstract interface for clinical NLP extraction.
    Every provider (Ollama, Cerebras, OpenAI) implements this.
    Services only call this interface — never the provider directly.
    To swap models: change LLM_PROVIDER in .env. Zero code change.
    """

    @abstractmethod
    async def extract(self, transcript: str) -> ConsultationData:
        """
        Takes a consultation transcript.
        Returns structured ConsultationData.
        Must validate output against the Pydantic schema.
        """
        pass

    @abstractmethod
    async def extract_stream(
        self, transcript: str
    ) -> AsyncGenerator[str, None]:
        """
        Streaming version — yields JSON tokens as they arrive.
        Used for SSE to React so chips populate in real time.
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable name for logging: 'ollama', 'cerebras' etc."""
        pass