from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config import settings
from routers import nlp

app = FastAPI(
    title="HMS Clinical AI Service",
    description="Voice → Transcript → Structured EMR data. Model-agnostic.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/")
def root():
    return {"message": "HMS Clinical AI Service is running 🚀"}

# Routers — add more as sprints progress
app.include_router(nlp.router)

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "env": settings.app_env,
        "llm_provider": settings.llm_provider,
        "stt_provider": settings.stt_provider,
    }
