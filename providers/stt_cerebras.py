"""
Cerebras STT Provider
---------------------
Uses Cerebras Whisper-large-v3 cloud API.
Faster cold start than local IndicWhisper.
Cost: $0.0004 per audio minute (~₹0.17 per 5-min consultation).

Use as fallback when IndicWhisper is not loaded yet,
or as primary on low-RAM machines that can't run local models.
"""

import asyncio
import logging
import tempfile
import os
from typing import AsyncGenerator

import httpx

from interfaces.stt_interface import STTProvider
from config import settings

logger = logging.getLogger(__name__)

CEREBRAS_STT_URL = "https://api.cerebras.ai/v1/audio/transcriptions"


class CerebrasSTT(STTProvider):
    """
    Cerebras Whisper-large-v3 cloud STT.
    Same interface as IndicWhisperSTT — swap via STT_PROVIDER=cerebras in .env
    """

    def __init__(self):
        if not settings.cerebras_api_key:
            raise ValueError("CEREBRAS_API_KEY not set in .env")
        self.api_key = settings.cerebras_api_key
        self.model   = settings.cerebras_stt_model

    @property
    def provider_name(self) -> str:
        return f"cerebras:{self.model}"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """
        Send audio to Cerebras Whisper API.
        Returns full transcript string.
        """
        # Determine file extension from mime type
        ext = {
            "audio/wav":  "wav",
            "audio/webm": "webm",
            "audio/mpeg": "mp3",
            "audio/ogg":  "ogg",
            "audio/mp4":  "mp4",
        }.get(mime_type, "wav")

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                CEREBRAS_STT_URL,
                headers=self._headers(),
                files={
                    "file":  (f"audio.{ext}", audio_bytes, mime_type),
                    "model": (None, self.model),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("text", "").strip()

    async def transcribe_stream(
        self, audio_bytes: bytes, mime_type: str = "audio/wav"
    ) -> AsyncGenerator[str, None]:
        """
        Cerebras doesn't support true streaming STT.
        Yields full transcript as single token after completion.
        """
        transcript = await self.transcribe(audio_bytes, mime_type)
        if transcript:
            yield transcript