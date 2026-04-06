import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from models.consultation import TranscriptRequest, ConsultationData
from services.nlp_service import nlp_service
from fastapi import UploadFile, File
from services.stt_service import stt_service
router = APIRouter(prefix="/nlp", tags=["NLP"])


@router.post("/extract", response_model=ConsultationData)
async def extract_entities(req: TranscriptRequest):
    """
    Non-streaming: returns full ConsultationData JSON.
    Use for background jobs or when React doesn't need live streaming.
    """
    if not req.transcript.strip():
        raise HTTPException(status_code=400, detail="T  ranscript is empty")
    return await nlp_service.extract(req.transcript)


@router.post("/extract/stream")
async def extract_entities_stream(req: TranscriptRequest):
    """
    Streaming SSE: yields JSON tokens as LLM generates them.
    React reads this stream and populates chips in real time.

    Event format:
      data: {"token": "...", "done": false}
      data: {"token": "", "done": true, "result": {...full ConsultationData...}}
    """
    if not req.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript is empty")

    async def event_generator():
        accumulated = ""
        try:
            async for token in nlp_service.extract_stream(req.transcript):
                accumulated += token
                yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"

            # Parse accumulated response and send final structured result
            result = nlp_service.provider._parse_response(accumulated)
            yield f"data: {json.dumps({'token': '', 'done': True, 'result': result.model_dump()})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # needed for NGINX not to buffer SSE
        },
    )


@router.get("/health")
async def nlp_health():
    return {
        "status": "ok",
        "provider": nlp_service.provider.provider_name,
        "fallback": nlp_service.fallback.provider_name if nlp_service.fallback else None,
    }
