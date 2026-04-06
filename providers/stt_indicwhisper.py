"""
IndicWhisper STT Provider
-------------------------
Uses AI4Bharat's IndicWhisper — fine-tuned Whisper on 22 Indian languages.
Runs fully on-prem. Free. MIT licence.
Best for: Tamil, Hindi, Telugu, Kannada, Bengali + code-mixed speech.

Model: ai4bharat/indicwhisper-medium
Fallback: openai/whisper-medium (if IndicWhisper download fails)

Requirements:
    pip install transformers torch torchaudio soundfile librosa

First run downloads ~1.5GB model to ~/.cache/huggingface/
Subsequent runs use cached model — no internet needed.
"""

import io
import logging
import asyncio
import tempfile
import os
from typing import AsyncGenerator

import torch
import soundfile as sf
import librosa
import numpy as np

from interfaces.stt_interface import STTProvider

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
SAMPLE_RATE     = 16000     # Whisper requires 16kHz mono
CHUNK_SECONDS   = 30        # max chunk length Whisper handles well
OVERLAP_SECONDS = 1         # overlap between chunks to avoid word cuts

# Model options in priority order
MODEL_OPTIONS = [
    "ai4bharat/indicwhisper-medium",   # best for Indian languages — try first
    "openai/whisper-medium",            # fallback if IndicWhisper download fails
]


class IndicWhisperSTT(STTProvider):
    """
    Local IndicWhisper STT provider.
    Implements STTProvider interface — swap via STT_PROVIDER=indicwhisper in .env
    """

    def __init__(self, model_id: str | None = None):
        self._model_id    = model_id
        self._pipe        = None   # loaded lazily on first call
        self._device      = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"IndicWhisperSTT initialised · device={self._device}")

    @property
    def provider_name(self) -> str:
        model = self._model_id or MODEL_OPTIONS[0]
        return f"indicwhisper:{model.split('/')[-1]}"

    # ── Lazy model loading ────────────────────────────────────────────────────
    def _load_pipeline(self):
        """Load model on first use. Downloads once, cached forever."""
        if self._pipe is not None:
            return

        from transformers import pipeline

        model_candidates = [self._model_id] if self._model_id else MODEL_OPTIONS

        for model_id in model_candidates:
            try:
                logger.info(f"Loading STT model: {model_id} ...")
                self._pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model_id,
                    device=0 if self._device == "cuda" else -1,
                    generate_kwargs={
                        "task":                "transcribe",
                        "language":            None,   # auto-detect Tamil/Hindi/English
                        "return_timestamps":   False,
                    },
                )
                self._model_id = model_id
                logger.info(f"STT model loaded: {model_id} on {self._device}")
                return
            except Exception as e:
                logger.warning(f"Could not load {model_id}: {e}")

        raise RuntimeError(
            "No STT model could be loaded. "
            "Run: pip install transformers torch torchaudio"
        )

    # ── Audio normalisation ───────────────────────────────────────────────────
    @staticmethod
    def _to_mono_16k(audio_bytes: bytes, mime_type: str) -> np.ndarray:
        """
        Convert any audio format → 16kHz mono float32 numpy array.
        Handles: wav, webm, mp3, ogg, m4a, opus
        """
        # Write to temp file so librosa/soundfile can detect format
        suffix = {
            "audio/wav":       ".wav",
            "audio/webm":      ".webm",
            "audio/mpeg":      ".mp3",
            "audio/ogg":       ".ogg",
            "audio/mp4":       ".m4a",
            "audio/opus":      ".opus",
            "audio/x-m4a":     ".m4a",
        }.get(mime_type, ".wav")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name

        try:
            audio, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)
            return audio.astype(np.float32)
        finally:
            os.unlink(tmp_path)

    @staticmethod
    def _split_into_chunks(audio: np.ndarray) -> list[np.ndarray]:
        """
        Split audio into overlapping 30-second chunks.
        Whisper accuracy drops on audio > 30 seconds.
        """
        chunk_len   = CHUNK_SECONDS   * SAMPLE_RATE
        overlap_len = OVERLAP_SECONDS * SAMPLE_RATE
        step        = chunk_len - overlap_len

        if len(audio) <= chunk_len:
            return [audio]

        chunks = []
        start  = 0
        while start < len(audio):
            end = min(start + chunk_len, len(audio))
            chunks.append(audio[start:end])
            if end == len(audio):
                break
            start += step

        logger.debug(f"Split audio into {len(chunks)} chunks")
        return chunks

    # ── Core transcription ────────────────────────────────────────────────────
    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str) -> str:
        """Synchronous transcription — runs in thread pool for async use."""
        self._load_pipeline()

        # Convert to 16kHz mono
        audio = self._to_mono_16k(audio_bytes, mime_type)

        if len(audio) == 0:
            return ""

        chunks  = self._split_into_chunks(audio)
        results = []

        for i, chunk in enumerate(chunks):
            logger.debug(f"Transcribing chunk {i+1}/{len(chunks)} "
                         f"({len(chunk)/SAMPLE_RATE:.1f}s)")
            result = self._pipe({"array": chunk, "sampling_rate": SAMPLE_RATE})
            text   = result.get("text", "").strip()
            if text:
                results.append(text)

        return " ".join(results)

    # ── STTProvider interface ─────────────────────────────────────────────────
    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """
        Async transcription — runs heavy model inference in thread pool
        so it doesn't block the FastAPI event loop.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._transcribe_sync,
            audio_bytes,
            mime_type,
        )

    async def transcribe_stream(
        self, audio_bytes: bytes, mime_type: str = "audio/wav"
    ) -> AsyncGenerator[str, None]:
        """
        Streaming transcription — yields each chunk's transcript as it completes.
        React shows partial transcript in real time for long recordings.
        """
        self._load_pipeline()
        audio  = self._to_mono_16k(audio_bytes, mime_type)
        chunks = self._split_into_chunks(audio)

        loop = asyncio.get_event_loop()
        for i, chunk in enumerate(chunks):
            result = await loop.run_in_executor(
                None,
                lambda c=chunk: self._pipe(
                    {"array": c, "sampling_rate": SAMPLE_RATE}
                ),
            )
            text = result.get("text", "").strip()
            if text:
                yield text + (" " if i < len(chunks) - 1 else "")