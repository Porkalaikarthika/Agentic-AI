from abc import ABC, abstractmethod
from typing import AsyncGenerator


class STTProvider(ABC):
    """
    Abstract interface for Speech-to-Text.
    Every provider (Ollama/Whisper, IndicWhisper, Cerebras) implements this.
    To swap: change STT_PROVIDER in .env. Zero code change.
    """

    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """
        Takes raw audio bytes.
        Returns full transcript string.
        """
        pass

    @abstractmethod
    async def transcribe_stream(
        self, audio_bytes: bytes, mime_type: str = "audio/wav"
    ) -> AsyncGenerator[str, None]:
        """
        Streaming version — yields transcript tokens as they arrive.
        Used for SSE to React.
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass