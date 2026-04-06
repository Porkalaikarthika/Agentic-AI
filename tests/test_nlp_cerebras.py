"""
Run:
    pytest tests/test_nlp_cerebras.py -v -s

Prerequisites:
    - .env must contain:
        LLM_PROVIDER=cerebras
        CEREBRAS_API_KEY=your_real_key
"""

import pytest
import sys, os

# Fix import path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.consultation import ConsultationData
from providers.llm_cerebras import CerebrasLLM


# ── Sample Transcripts ───────────────────────────────────────────────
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


# ── Basic Extraction Test ────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_extraction_basic():
    llm = CerebrasLLM()

    result = await llm.extract(ENGLISH_TRANSCRIPT)

    print("\n🔥 USING CEREBRAS")
    print(f"✓ Symptoms: {result.symptoms}")
    print(f"✓ Vitals BP: {result.vitals.bp}")
    print(f"✓ Allergies: {result.allergies}")
    print(f"✓ Medications: {[m.name for m in result.medications]}")

    assert isinstance(result, ConsultationData)


# ── BP Extraction ────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_extracts_bp():
    llm = CerebrasLLM()

    result = await llm.extract(ENGLISH_TRANSCRIPT)

    assert result.vitals.bp is not None, "BP should be extracted"
    assert "148" in result.vitals.bp or "94" in result.vitals.bp


# ── Allergy Extraction ───────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_extracts_allergy():
    llm = CerebrasLLM()

    result = await llm.extract(ENGLISH_TRANSCRIPT)

    allergies_lower = [a.lower() for a in result.allergies]
    assert any("penicillin" in a for a in allergies_lower), \
        f"Penicillin allergy not found. Got: {result.allergies}"


# ── Medication Extraction ────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_extracts_medication():
    llm = CerebrasLLM()

    result = await llm.extract(ENGLISH_TRANSCRIPT)

    med_names = [m.name.lower() for m in result.medications]
    assert any("paracetamol" in m for m in med_names), \
        f"Paracetamol not found in meds. Got: {med_names}"


# ── Tamil Mixed Input ────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_tamil_mixed():
    llm = CerebrasLLM()

    result = await llm.extract(TAMIL_MIXED_TRANSCRIPT)

    assert isinstance(result, ConsultationData)
    print(f"\n✓ Tamil Symptoms: {result.symptoms}")
    print(f"✓ Tamil BP: {result.vitals.bp}")


# ── Empty Input Safety ───────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_empty_input():
    llm = CerebrasLLM()

    result = await llm.extract("")

    assert isinstance(result, ConsultationData)


# ── Streaming Test ───────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_cerebras_stream():
    llm = CerebrasLLM()

    tokens = []

    async for token in llm.extract_stream(ENGLISH_TRANSCRIPT):
        tokens.append(token)
        if len(tokens) > 5:
            break

    assert len(tokens) > 0, "Stream yielded no tokens"
    print(f"\n✓ Stream working — first tokens: {''.join(tokens[:5])!r}")


# ── Optional: Quick manual run ───────────────────────────────────────
if __name__ == "__main__":
    import asyncio

    async def run():
        llm = CerebrasLLM()
        print("Testing Cerebras extraction...\n")

        result = await llm.extract(ENGLISH_TRANSCRIPT)

        print(f"Symptoms:    {result.symptoms}")
        print(f"Diagnosis:   {result.diagnosis}")
        print(f"Medications: {[(m.name, m.dose, m.frequency) for m in result.medications]}")
        print(f"Allergies:   {result.allergies}")
        print(f"Vitals:      BP={result.vitals.bp} Temp={result.vitals.temperature} SpO2={result.vitals.spo2}")

    asyncio.run(run())