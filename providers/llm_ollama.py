import json, re
import time
from typing import AsyncGenerator
import httpx

from interfaces.llm_interface import LLMProvider
from models.consultation import ConsultationData, Medication, VitalSigns
from config import settings

SYSTEM_PROMPT = """You are a clinical data extractor for an Indian hospital EMR system.
Your only job is to read a doctor-patient consultation and output a JSON object.

CRITICAL: Output ONLY the JSON. No intro text. No explanation. No markdown fences. Start your response with { and end with }.

JSON structure you must follow exactly:
{"symptoms":[],"diagnosis":[],"medications":[],"allergies":[],"vitals":{"bp":null,"pulse":null,"temperature":null,"spo2":null,"weight":null,"rbs":null},"duration":null,"followup":null,"notes":null}

Field rules:
- symptoms: list of strings e.g. ["fever", "headache", "dry cough"]
- diagnosis: list of strings e.g. ["viral URTI"]
- medications: list of objects e.g. [{"name":"Paracetamol","dose":"650mg","frequency":"TID","duration":"5 days"}]
- allergies: list of drug names patient is allergic to e.g. ["Penicillin"]
- vitals.bp: blood pressure as "systolic/diastolic" e.g. "148/94"
- vitals.temperature: with unit e.g. "102.8F" or "38.5C"
- vitals.spo2: e.g. "97%"
- duration: how long symptoms have been present e.g. "4 days"
- followup: when to return e.g. "5 days"
- Use null for missing strings, [] for missing lists

EXAMPLE INPUT:
Patient has fever 3 days, cough. BP 130/80. Allergic to Sulpha drugs. Give Paracetamol 500mg twice daily.

EXAMPLE OUTPUT:
{"symptoms":["fever","cough"],"diagnosis":[],"medications":[{"name":"Paracetamol","dose":"500mg","frequency":"twice daily","duration":null}],"allergies":["Sulpha"],"vitals":{"bp":"130/80","pulse":null,"temperature":null,"spo2":null,"weight":null,"rbs":null},"duration":"3 days","followup":null,"notes":null}"""


class OllamaLLM(LLMProvider):

    def __init__(self):
        self.base_url = settings.ollama_base_url
        self.model    = settings.ollama_llm_model

    @property
    def provider_name(self) -> str:
        return f"ollama:{self.model}"

    def _parse_response(self, raw: str) -> ConsultationData:
        """
        Parse LLM output → ConsultationData.
        Never crashes — always returns something usable.
        Handles: markdown fences, extra text before/after JSON, truncated JSON.
        """
        if not raw or not raw.strip():
            return ConsultationData(notes="Empty response from model")

        # Step 1: strip markdown fences
        cleaned = re.sub(r"```json|```", "", raw).strip()

        # Step 2: find the outermost { ... } block
        start = cleaned.find("{")
        if start == -1:
            return ConsultationData(notes=f"No JSON found. Raw: {raw[:300]}")

        # Walk to find matching closing brace (handles truncated responses)
        depth = 0
        end = start
        for i, ch in enumerate(cleaned[start:], start):
            if ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break

        json_str = cleaned[start:end]

        try:
            d = json.loads(json_str)
        except json.JSONDecodeError:
            # Try fixing common issues: trailing commas, single quotes
            json_str = re.sub(r",\s*([}\]])", r"\1", json_str)  # trailing commas
            json_str = json_str.replace("'", '"')                 # single → double quotes
            try:
                d = json.loads(json_str)
            except Exception as e:
                return ConsultationData(notes=f"Parse error: {e} | raw: {raw[:300]}")

        # Step 3: build ConsultationData safely
        meds = []
        for m in (d.get("medications") or []):
            if isinstance(m, dict) and m.get("name"):
                meds.append(Medication(
                    name      = str(m.get("name", "")),
                    dose      = m.get("dose"),
                    frequency = m.get("frequency"),
                    duration  = m.get("duration"),
                ))

        v = d.get("vitals") or {}
        if not isinstance(v, dict):
            v = {}

        # Normalise BP: accept "148 over 94", "148-94", "148/94"
        bp = v.get("bp")
        if bp:
            bp = re.sub(r"\s*over\s*|\s*-\s*", "/", str(bp), flags=re.IGNORECASE)

        return ConsultationData(
            symptoms    = [str(s) for s in (d.get("symptoms") or [])],
            diagnosis   = [str(s) for s in (d.get("diagnosis") or [])],
            medications = meds,
            allergies   = [str(s) for s in (d.get("allergies") or [])],
            vitals      = VitalSigns(
                bp          = bp,
                pulse       = v.get("pulse"),
                temperature = v.get("temperature"),
                spo2        = v.get("spo2"),
                weight      = v.get("weight"),
                rbs         = v.get("rbs"),
            ),
            duration = d.get("duration"),
            followup = d.get("followup"),
            notes    = d.get("notes"),
        )

    async def extract(self, transcript: str) -> ConsultationData:
        start = time.time()
        """
        Non-streaming extraction.
        Uses Ollama's format='json' to force JSON output — much more reliable
        than asking the model to output JSON via prompt alone.
        """
        prompt = (
            f"Extract all clinical entities from this consultation transcript "
            f"and return as JSON:\n\n{transcript}"
        )
        payload = {
            "model":  self.model,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": False,
            "format": "json",           # ← forces Ollama to output valid JSON
            "options": {
                "temperature": 0.0,     # 0 = deterministic, no hallucination
                "num_predict": 1024,
            },
        }
        async with httpx.AsyncClient(timeout=90) as client:
            resp = await client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            elapsed = time.time() - start
            print(f"⏱ Ollama ({self.model}): {elapsed:.2f}s") 
        return self._parse_response(raw)

    async def extract_stream(self, transcript: str) -> AsyncGenerator[str, None]:
        payload = {
            "model":  self.model,
            "prompt": f"Extract clinical entities from this consultation:\n\n{transcript}",
            "system": SYSTEM_PROMPT,
            "stream": True,
            "options": {"temperature": 0.1, "num_predict": 1024},
        }
        accumulated = ""
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST", f"{self.base_url}/api/generate", json=payload
            ) as resp:
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        accumulated += token
                        yield token
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue