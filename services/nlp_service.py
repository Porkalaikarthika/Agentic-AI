import json
import logging
from time import time
from typing import AsyncGenerator

from config import settings
from interfaces.llm_interface import LLMProvider
from models.consultation import ConsultationData

logger = logging.getLogger(__name__)


def _load_provider() -> LLMProvider:
    """
    Factory: reads LLM_PROVIDER from .env, returns correct implementation.
    This is the ONLY place provider names are referenced.
    """
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from providers.llm_ollama import OllamaLLM
        return OllamaLLM()

    elif provider == "cerebras":
        from providers.llm_cerebras import CerebrasLLM
        return CerebrasLLM()

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER='{provider}'. "
            "Valid values: ollama | cerebras"
        )


def _load_fallback() -> LLMProvider | None:
    """Returns fallback provider (Ollama) if primary is not already Ollama."""
    if settings.llm_provider.lower() != "ollama":
        try:
            from providers.llm_ollama import OllamaLLM
            return OllamaLLM()
        except Exception:
            return None
    return None


class NLPService:

    def __init__(self):
        self.provider  = _load_provider()
        self.fallback  = _load_fallback()

        print("👉 LLM PROVIDER:", settings.llm_provider)
        print("👉 CEREBRAS KEY:", settings.cerebras_api_key) 
        logger.info(f"NLP provider: {self.provider.provider_name}")

    async def extract(self, transcript: str) -> ConsultationData:
        """Extract entities. Falls back to Ollama if primary fails."""
        start = time.time() 
        try:
            result = await self.provider.extract(transcript)
            elapsed = time.time() - start
            print(f"⏱ {self.provider.provider_name}: {elapsed:.2f}s") 
            logger.info(f"Extracted via {self.provider.provider_name}")
            return result
        except Exception as e:
            elapsed = time.time() - start
            print(f"⏱ {self.provider.provider_name}: {elapsed:.2f}s") 
            logger.warning(f"{self.provider.provider_name} failed: {e}")
            if self.fallback:
                logger.info(f"Falling back to {self.fallback.provider_name}")
                start_fb = time.time()
                result = await self.fallback.extract(transcript)
                print(f"⏱ Fallback {self.fallback.provider_name}: {time.time() - start_fb:.2f}s")

                return result
            
            return ConsultationData(
                notes=f"Extraction failed: {e}. Please fill fields manually."
            )

    async def extract_stream(
        self, transcript: str
    ) -> AsyncGenerator[str, None]:
        """
        Streaming extraction — yields tokens as SSE to React.
        React renders chips progressively as tokens arrive.
        Falls back to non-streaming if primary stream fails.
        """
        try:
            async for token in self.provider.extract_stream(transcript):
                yield token
        except Exception as e:
            logger.warning(f"Stream failed on {self.provider.provider_name}: {e}")
            if self.fallback:
                logger.info(f"Fallback stream via {self.fallback.provider_name}")
                async for token in self.fallback.extract_stream(transcript):
                    yield token
            else:
                # Last resort: yield error as JSON so React can show a message
                yield json.dumps({"error": str(e)})


# Module-level singleton — created once on import
nlp_service = NLPService()