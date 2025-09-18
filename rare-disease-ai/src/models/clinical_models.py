"""Clinical data models for the Rare Disease AI system."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from enum import Enum


class SeverityLevel(str, Enum):
    """Severity levels for symptoms and conditions."""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


class ConfidenceLevel(str, Enum):
    """Confidence levels for diagnostic hypotheses."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class Patient(BaseModel):
    """Patient information model."""
    patient_id: str = Field(..., description="Unique patient identifier")
    age: Optional[int] = Field(None, description="Patient age in years")
    gender: Optional[str] = Field(None, description="Patient gender")
    ethnicity: Optional[str] = Field(None, description="Patient ethnicity")
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class ClinicalNote(BaseModel):
    """Clinical note model."""
    note_id: str = Field(..., description="Unique note identifier")
    patient_id: str = Field(..., description="Associated patient ID")
    note_type: str = Field(..., description="Type of clinical note")
    content: str = Field(..., description="Raw text content of the note")
    timestamp: datetime = Field(..., description="When the note was created")
    provider: Optional[str] = Field(None, description="Healthcare provider who wrote the note")
    department: Optional[str] = Field(None, description="Department where note was created")
    
    # Extracted entities
    extracted_symptoms: List[str] = Field(default_factory=list)
    extracted_diseases: List[str] = Field(default_factory=list)
    extracted_medications: List[str] = Field(default_factory=list)
    extracted_procedures: List[str] = Field(default_factory=list)


class Symptom(BaseModel):
    """Symptom model."""
    symptom_id: str = Field(..., description="Unique symptom identifier")
    name: str = Field(..., description="Symptom name")
    description: Optional[str] = Field(None, description="Detailed symptom description")
    severity: Optional[SeverityLevel] = Field(None, description="Symptom severity")
    onset_date: Optional[datetime] = Field(None, description="When symptom first appeared")
    duration: Optional[str] = Field(None, description="Duration of symptom")
    frequency: Optional[str] = Field(None, description="How often symptom occurs")
    
    # Ontology mappings
    hpo_id: Optional[str] = Field(None, description="HPO ontology ID")
    snomed_id: Optional[str] = Field(None, description="SNOMED CT ID")
    icd10_id: Optional[str] = Field(None, description="ICD-10 code")


class LabResult(BaseModel):
    """Laboratory result model."""
    lab_id: str = Field(..., description="Unique lab result identifier")
    patient_id: str = Field(..., description="Associated patient ID")
    test_name: str = Field(..., description="Name of the laboratory test")
    test_value: Union[float, str] = Field(..., description="Test result value")
    unit: Optional[str] = Field(None, description="Unit of measurement")
    reference_range: Optional[str] = Field(None, description="Normal reference range")
    abnormal_flag: Optional[str] = Field(None, description="Flag indicating if result is abnormal")
    timestamp: datetime = Field(..., description="When the test was performed")
    lab_name: Optional[str] = Field(None, description="Laboratory that performed the test")


class Medication(BaseModel):
    """Medication model."""
    medication_id: str = Field(..., description="Unique medication identifier")
    patient_id: str = Field(..., description="Associated patient ID")
    drug_name: str = Field(..., description="Name of the medication")
    generic_name: Optional[str] = Field(None, description="Generic drug name")
    dosage: Optional[str] = Field(None, description="Medication dosage")
    frequency: Optional[str] = Field(None, description="How often medication is taken")
    start_date: Optional[datetime] = Field(None, description="When medication was started")
    end_date: Optional[datetime] = Field(None, description="When medication was stopped")
    indication: Optional[str] = Field(None, description="Reason for taking medication")
    
    # Drug ontology mappings
    rxnorm_id: Optional[str] = Field(None, description="RxNorm identifier")
    atc_code: Optional[str] = Field(None, description="ATC classification code")


class Diagnosis(BaseModel):
    """Diagnosis model."""
    diagnosis_id: str = Field(..., description="Unique diagnosis identifier")
    patient_id: str = Field(..., description="Associated patient ID")
    disease_name: str = Field(..., description="Name of the disease")
    icd10_code: Optional[str] = Field(None, description="ICD-10 diagnosis code")
    icd9_code: Optional[str] = Field(None, description="ICD-9 diagnosis code")
    diagnosis_date: Optional[datetime] = Field(None, description="When diagnosis was made")
    confidence: Optional[ConfidenceLevel] = Field(None, description="Confidence in diagnosis")
    status: str = Field(default="active", description="Diagnosis status")
    
    # Ontology mappings
    ordo_id: Optional[str] = Field(None, description="ORDO disease ID")
    mondo_id: Optional[str] = Field(None, description="MONDO disease ID")


class Evidence(BaseModel):
    """Evidence supporting a diagnostic hypothesis."""
    evidence_id: str = Field(..., description="Unique evidence identifier")
    source_type: str = Field(..., description="Type of evidence source")
    source_id: str = Field(..., description="ID of the source document/record")
    content: str = Field(..., description="Evidence content")
    relevance_score: float = Field(..., description="Relevance score (0-1)")
    confidence: float = Field(..., description="Confidence in evidence (0-1)")
    
    # Source metadata
    title: Optional[str] = Field(None, description="Title of source document")
    authors: Optional[List[str]] = Field(None, description="Authors of source")
    publication_date: Optional[datetime] = Field(None, description="Publication date")
    url: Optional[str] = Field(None, description="URL to source")


class DiagnosticHypothesis(BaseModel):
    """Diagnostic hypothesis generated by the AI system."""
    hypothesis_id: str = Field(..., description="Unique hypothesis identifier")
    patient_id: str = Field(..., description="Associated patient ID")
    disease_name: str = Field(..., description="Proposed disease name")
    disease_id: Optional[str] = Field(None, description="Disease ontology ID")
    
    # Hypothesis details
    confidence_score: float = Field(..., description="Overall confidence score (0-1)")
    confidence_level: ConfidenceLevel = Field(..., description="Categorical confidence level")
    reasoning: str = Field(..., description="AI reasoning for this hypothesis")
    differential_rank: int = Field(..., description="Rank among differential diagnoses")
    
    # Supporting evidence
    supporting_evidence: List[Evidence] = Field(default_factory=list)
    supporting_symptoms: List[str] = Field(default_factory=list)
    supporting_lab_results: List[str] = Field(default_factory=list)
    
    # Clinical recommendations
    recommended_tests: List[str] = Field(default_factory=list)
    recommended_consultations: List[str] = Field(default_factory=list)
    treatment_options: List[str] = Field(default_factory=list)
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.now)
    model_version: str = Field(..., description="AI model version used")
    processing_time: Optional[float] = Field(None, description="Time taken to generate hypothesis")


class QueryRequest(BaseModel):
    """Request model for diagnostic queries."""
    query_id: str = Field(..., description="Unique query identifier")
    patient_id: Optional[str] = Field(None, description="Patient ID if querying existing patient")
    query_text: str = Field(..., description="Natural language query text")
    query_type: str = Field(default="diagnostic", description="Type of query")
    
    # Optional context
    symptoms: List[str] = Field(default_factory=list)
    lab_results: List[Dict[str, Any]] = Field(default_factory=list)
    medications: List[str] = Field(default_factory=list)
    age: Optional[int] = Field(None)
    gender: Optional[str] = Field(None)
    
    # Query parameters
    max_hypotheses: int = Field(default=5, description="Maximum number of hypotheses to return")
    include_evidence: bool = Field(default=True, description="Whether to include supporting evidence")
    confidence_threshold: float = Field(default=0.5, description="Minimum confidence threshold")


class QueryResponse(BaseModel):
    """Response model for diagnostic queries."""
    response_id: str = Field(..., description="Unique response identifier")
    query_id: str = Field(..., description="Associated query ID")
    
    # Results
    hypotheses: List[DiagnosticHypothesis] = Field(default_factory=list)
    processing_time: float = Field(..., description="Total processing time in seconds")
    model_version: str = Field(..., description="AI model version used")
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.now)
    status: str = Field(default="success", description="Response status")
    error_message: Optional[str] = Field(None, description="Error message if failed")
