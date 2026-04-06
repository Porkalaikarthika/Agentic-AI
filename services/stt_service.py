"""
STT Service
-----------
Reads STT_PROVIDER from .env, loads the right provider.
Handles fallback: IndicWhisper → Cerebras → error.

Business logic only calls this service — never providers directly.
To swap STT model: change STT_PROVIDER in .env, restart. Zero code change.
"""

import logging
from typing import AsyncGenerator

from config import settings
from interfaces.stt_interface import STTProvider

logger = logging.getLogger(__name__)


def _load_provider() -> STTProvider:
    """
    Factory: reads STT_PROVIDER env var, returns correct implementation.
    This is the only place provider names are referenced.
    """
    provider = settings.stt_provider.lower()

    if provider == "indicwhisper":
        from providers.stt_indicwhisper import IndicWhisperSTT
        return IndicWhisperSTT()

    elif provider == "cerebras":
        from providers.stt_cerebras import CerebrasSTT
        return CerebrasSTT()

    elif provider == "ollama":
        # Ollama Whisper — for local dev if IndicWhisper is too heavy
        from providers.stt_indicwhisper import IndicWhisperSTT
        return IndicWhisperSTT(model_id="openai/whisper-small")

    else:
        raise ValueError(
            f"Unknown STT_PROVIDER='{provider}'. "
            "Valid values: indicwhisper | cerebras | ollama"
        )


def _load_fallback(primary: str) -> STTProvider | None:
    """
    Returns Cerebras as fallback if primary is not Cerebras.
    Returns None if no fallback available.
    """
    if primary != "cerebras" and settings.cerebras_api_key:
        try:
            from providers.stt_cerebras import CerebrasSTT
            return CerebrasSTT()
        except Exception as e:
            logger.warning(f"Cerebras STT fallback unavailable: {e}")
    return None


class STTService:

    def __init__(self):
        self.provider = _load_provider()
        self.fallback = _load_fallback(settings.stt_provider.lower())
        logger.info(
            f"STT provider: {self.provider.provider_name} · "
            f"fallback: {self.fallback.provider_name if self.fallback else 'none'}"
        )

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """
        Transcribe audio → text.
        Falls back to Cerebras if primary fails.
        """
        try:
            result = await self.provider.transcribe(audio_bytes, mime_type)
            logger.info(
                f"Transcribed {len(audio_bytes)//1024}KB "
                f"via {self.provider.provider_name} → {len(result)} chars"
            )
            return result
        except Exception as e:
            logger.warning(f"{self.provider.provider_name} failed: {e}")
            if self.fallback:
                logger.info(f"STT fallback → {self.fallback.provider_name}")
                return await self.fallback.transcribe(audio_bytes, mime_type)
            raise

    async def transcribe_stream(
        self, audio_bytes: bytes, mime_type: str = "audio/wav"
    ) -> AsyncGenerator[str, None]:
        """
        Streaming transcription — yields chunks as they complete.
        React shows partial transcript live for long recordings.
        """
        try:
            async for chunk in self.provider.transcribe_stream(audio_bytes, mime_type):
                yield chunk
        except Exception as e:
            logger.warning(f"STT stream failed: {e}")
            if self.fallback:
                async for chunk in self.fallback.transcribe_stream(audio_bytes, mime_type):
                    yield chunk
            else:
                raise


# Module-level singleton
stt_service = STTService()