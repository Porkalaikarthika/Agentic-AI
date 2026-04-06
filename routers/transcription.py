import json
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse

from services.stt_service import stt_service

router  = APIRouter(prefix="/stt", tags=["STT"])
logger  = logging.getLogger(__name__)


@router.post("/transcribe")
async def transcribe(
    audio:      UploadFile = File(...),
    patient_id: int        = Form(default=0),
):
    """
    Non-streaming transcription.
    React sends: multipart/form-data with audio file + patient_id.
    Returns: { "transcript": "...", "provider": "..." }
    """
    if not audio.content_type or not audio.content_type.startswith("audio/"):
        raise HTTPException(400, "File must be an audio type (audio/wav, audio/webm etc)")

    audio_bytes = await audio.read()
    if len(audio_bytes) == 0:
        raise HTTPException(400, "Audio file is empty")

    transcript = await stt_service.transcribe(audio_bytes, audio.content_type)

    logger.info(f"patient={patient_id} transcript_len={len(transcript)}")
    return {
        "transcript": transcript,
        "provider":   stt_service.provider.provider_name,
        "patient_id": patient_id,
    }


@router.post("/transcribe/stream")
async def transcribe_stream(
    audio:      UploadFile = File(...),
    patient_id: int        = Form(default=0),
):
    """
    Streaming transcription via SSE.
    Yields transcript chunks as each 30-second audio chunk is processed.
    React shows partial transcript live.

    SSE event format:
      data: {"chunk": "Patient has fever...", "done": false}
      data: {"chunk": "", "done": true, "full_transcript": "..."}
    """
    if not audio.content_type or not audio.content_type.startswith("audio/"):
        raise HTTPException(400, "File must be audio/*")

    audio_bytes = await audio.read()
    if len(audio_bytes) == 0:
        raise HTTPException(400, "Empty audio")

    async def event_generator():
        full = []
        try:
            async for chunk in stt_service.transcribe_stream(
                audio_bytes, audio.content_type
            ):
                full.append(chunk)
                yield f"data: {json.dumps({'chunk': chunk, 'done': False})}\n\n"

            full_transcript = "".join(full)
            yield f"data: {json.dumps({'chunk': '', 'done': True, 'full_transcript': full_transcript})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering":"no",
        },
    )


@router.get("/health")
async def stt_health():
    return {
        "status":   "ok",
        "provider": stt_service.provider.provider_name,
        "fallback": stt_service.fallback.provider_name if stt_service.fallback else None,
    }