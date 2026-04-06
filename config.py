from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # 🌍 Environment
    app_env: str = "dev"

    # 🤖 LLM Provider (ollama / cerebras / openai)
    llm_provider: str = "cerebras"

    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "gemma2:2b"
    # 🔑 API Keys
    cerebras_llm_model: str = "llama3.1-8b"
    cerebras_api_key: str | None = None
    openai_api_key: str | None = None
    cerebras_stt_model: str = "whisper-large-v3"
    # 🔊 STT Provider
    stt_provider: str = "indicwhisper"

    # 🗄️ Database
    db_url: str = "sqlite:///./app.db"

    # 🌐 CORS
    cors_origins: str = "*"

    # Convert comma-separated string → list
    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    class Config:
        env_file = ".env"   # 🔥 reads from .env file
        extra = "ignore"


# Singleton instance
settings = Settings()