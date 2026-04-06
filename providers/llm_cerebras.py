import json, re
import time
from typing import AsyncGenerator
import httpx

from interfaces.llm_interface import LLMProvider
from models.consultation import ConsultationData, Medication, VitalSigns
from config import settings
from providers.llm_ollama import SYSTEM_PROMPT   # same prompt — reused


class CerebrasLLM(LLMProvider):
    """
    Cerebras llama-3.3-70b provider.
    Same interface as OllamaLLM — swap with LLM_PROVIDER=cerebras in .env.
    """

    BASE_URL = "https://api.cerebras.ai/v1"

    def __init__(self):
        self.api_key = settings.cerebras_api_key
        self.model   = settings.cerebras_llm_model
        if not self.api_key:
            raise ValueError("CEREBRAS_API_KEY not set in .env")

    @property
    def provider_name(self) -> str:
        return f"cerebras:{self.model}"

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _parse_response(self, raw: str) -> ConsultationData:
        cleaned = re.sub(r"```json|```", "", raw).strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            return ConsultationData(notes=f"Parse failed: {raw[:200]}")
        try:
            d = json.loads(match.group())
            meds = [
                Medication(
                    name=m.get("name", ""),
                    dose=m.get("dose"),
                    frequency=m.get("frequency"),
                    duration=m.get("duration"),
                )
                for m in (d.get("medications") or [])
                if m.get("name")
            ]
            v = d.get("vitals") or {}
            return ConsultationData(
                symptoms   = d.get("symptoms") or [],
                diagnosis  = d.get("diagnosis") or [],
                medications= meds,
                allergies  = d.get("allergies") or [],
                vitals     = VitalSigns(**{k: v.get(k) for k in VitalSigns.model_fields}),
                duration   = d.get("duration"),
                followup   = d.get("followup"),
                notes      = d.get("notes"),
            )
        except Exception as e:
            return ConsultationData(notes=f"Parse error: {e}")

    async def extract(self, transcript: str) -> ConsultationData:
        start = time.time()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Extract clinical entities:\n\n{transcript}"},
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.BASE_URL}/chat/completions",
                headers=self._headers(), json=payload
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
        print("🔥 ENTERED CEREBRAS EXTRACT")    
        elapsed = time.time() - start
        print(f"⏱ Cerebras ({self.model}): {elapsed:.2f}s")
        return self._parse_response(raw)

    async def extract_stream(self, transcript: str) -> AsyncGenerator[str, None]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Extract clinical entities:\n\n{transcript}"},
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST", f"{self.BASE_URL}/chat/completions",
                headers=self._headers(), json=payload
            ) as resp:
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        token = chunk["choices"][0]["delta"].get("content", "")
                        if token:
                            yield token
                    except (json.JSONDecodeError, KeyError):
                        continue