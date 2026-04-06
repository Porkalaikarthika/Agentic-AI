"""
Run: pytest tests/test_nlp.py -v
These tests run against your local Ollama instance.
Ollama must be running: ollama serve
Model must be pulled:   ollama pull gemma2:2b
"""
import asyncio
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.consultation import ConsultationData
from providers.llm_ollama import OllamaLLM

# ── Sample transcripts ───────────────────────────────────────────────
ENGLISH_TRANSCRIPT = """
Doctor: Good morning. What brings you in today?
Patient: I have fever for 4 days, headache and dry cough.
Doctor: Any other symptoms?
Patient: Yes, body pain and sore throat.
Doctor: You are allergic to Penicillin correct?
Patient: Yes doctor.
Doctor: Blood pressure is 148 over 94. Temperature 102.8 Fahrenheit. SpO2 97 percent.
Diagnosis: Viral upper respiratory tract infection.
Prescribe Paracetamol 650mg three times a day for 5 days.
Cetirizine 10mg once at night. Follow up in 5 days.
"""

TAMIL_MIXED_TRANSCRIPT = """
Doctor: என்ன problem?
Patient: Fever 4 days-ஆ irukku doctor. Headache also irukku.
Doctor: Cough irukka?
Patient: Dry cough irukku. Penicillin allergy irukku doctor.
Doctor: BP 148/94. Temp 102.8F. SpO2 97%.
Diagnosis: Viral URTI. Paracetamol 650mg TID kudunga. Follow up 5 days.
"""


@pytest.mark.asyncio
async def test_english_extraction_basic():
    """Verify LLM returns valid ConsultationData for English input."""
    llm = OllamaLLM()
    result = await llm.extract(ENGLISH_TRANSCRIPT)

    assert isinstance(result, ConsultationData)
    print(f"\n✓ Symptoms: {result.symptoms}")
    print(f"✓ Vitals BP: {result.vitals.bp}")
    print(f"✓ Allergies: {result.allergies}")
    print(f"✓ Medications: {[m.name for m in result.medications]}")


@pytest.mark.asyncio
async def test_english_extracts_bp():
    llm = OllamaLLM()
    result = await llm.extract(ENGLISH_TRANSCRIPT)
    assert result.vitals.bp is not None, "BP should be extracted"
    assert "148" in result.vitals.bp or "94" in result.vitals.bp


@pytest.mark.asyncio
async def test_english_extracts_allergy():
    llm = OllamaLLM()
    result = await llm.extract(ENGLISH_TRANSCRIPT)
    allergies_lower = [a.lower() for a in result.allergies]
    assert any("penicillin" in a for a in allergies_lower), \
        f"Penicillin allergy not found. Got: {result.allergies}"


@pytest.mark.asyncio
async def test_english_extracts_medication():
    llm = OllamaLLM()
    result = await llm.extract(ENGLISH_TRANSCRIPT)
    med_names = [m.name.lower() for m in result.medications]
    assert any("paracetamol" in m for m in med_names), \
        f"Paracetamol not found in meds. Got: {med_names}"


@pytest.mark.asyncio
async def test_tamil_mixed_does_not_crash():
    """Tamil code-mixed input must return valid schema (not crash)."""
    llm = OllamaLLM()
    result = await llm.extract(TAMIL_MIXED_TRANSCRIPT)
    assert isinstance(result, ConsultationData), "Must return ConsultationData"
    print(f"\n✓ Tamil result - Symptoms: {result.symptoms}")
    print(f"✓ Tamil result - BP: {result.vitals.bp}")


@pytest.mark.asyncio
async def test_empty_input_returns_schema():
    """Empty input must never crash — returns empty ConsultationData."""
    llm = OllamaLLM()
    result = await llm.extract("")
    assert isinstance(result, ConsultationData)


@pytest.mark.asyncio
async def test_stream_yields_tokens():
    """Streaming must yield at least some tokens."""
    llm = OllamaLLM()
    tokens = []
    async for token in llm.extract_stream(ENGLISH_TRANSCRIPT):
        tokens.append(token)
        if len(tokens) > 5:
            break
    assert len(tokens) > 0, "Stream yielded no tokens"
    print(f"\n✓ Stream working — first tokens: {''.join(tokens[:5])!r}")


if __name__ == "__main__":
    # Quick smoke test without pytest
    async def run():
        llm = OllamaLLM()
        print("Testing English extraction...")
        result = await llm.extract(ENGLISH_TRANSCRIPT)
        print(f"Symptoms:    {result.symptoms}")
        print(f"Diagnosis:   {result.diagnosis}")
        print(f"Medications: {[(m.name, m.dose, m.frequency) for m in result.medications]}")
        print(f"Allergies:   {result.allergies}")
        print(f"Vitals:      BP={result.vitals.bp} Temp={result.vitals.temperature} SpO2={result.vitals.spo2}")

    asyncio.run(run())