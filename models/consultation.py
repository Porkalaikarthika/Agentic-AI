from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class VitalSigns(BaseModel):
    bp: Optional[str] = None          # "148/94"
    pulse: Optional[str] = None       # "92"
    temperature: Optional[str] = None # "102.8°F"
    spo2: Optional[str] = None        # "97%"
    weight: Optional[str] = None      # "72 kg"
    rbs: Optional[str] = None         # "218 mg/dL"


class Medication(BaseModel):
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None


class ConsultationData(BaseModel):
    """
    The fixed output contract.
    Every LLM provider MUST return data matching this schema.
    React always reads this — never the raw LLM output.
    """
    symptoms:    list[str]       = Field(default_factory=list)
    diagnosis:   list[str]       = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    allergies:   list[str]       = Field(default_factory=list)
    vitals:      VitalSigns      = Field(default_factory=VitalSigns)
    duration:    Optional[str]   = None   # "4 days"
    followup:    Optional[str]   = None   # "5 days"
    notes:       Optional[str]   = None


class TranscriptRequest(BaseModel):
    patient_id: int
    transcript: str


class ConsultationSaveRequest(BaseModel):
    patient_id: int
    transcript: str
    data: ConsultationData
    doctor_edits: Optional[dict] = None   # what doctor changed vs AI output