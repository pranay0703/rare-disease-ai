"""PostgreSQL database client for structured EHR data operations."""

import logging
import pandas as pd
from typing import List, Dict, Any, Optional, Union
from sqlalchemy import create_engine, text, MetaData, Table, Column, String, Integer, Float, DateTime, Text, Boolean
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager

from ..config import settings
from ..models.clinical_models import Patient, ClinicalNote, LabResult, Medication, Diagnosis

logger = logging.getLogger(__name__)


class PostgresClient:
    """PostgreSQL client for structured EHR data operations."""
    
    def __init__(self):
        """Initialize PostgreSQL client."""
        self.host = settings.postgres_host
        self.port = settings.postgres_port
        self.database = settings.postgres_db
        self.user = settings.postgres_user
        self.password = settings.postgres_password
        
        # Create connection string
        self.connection_string = (
            f"postgresql://{self.user}:{self.password}@"
            f"{self.host}:{self.port}/{self.database}"
        )
        
        self.engine = None
        self.SessionLocal = None
    
    def connect(self) -> bool:
        """Connect to PostgreSQL database."""
        try:
            self.engine = create_engine(
                self.connection_string,
                pool_pre_ping=True,
                pool_recycle=300
            )
            
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            
            # Create session factory
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            
            logger.info("Successfully connected to PostgreSQL")
            return True
        except SQLAlchemyError as e:
            logger.error(f"Failed to connect to PostgreSQL: {e}")
            return False
    
    def close(self):
        """Close PostgreSQL connection."""
        if self.engine:
            self.engine.dispose()
            logger.info("PostgreSQL connection closed")
    
    @contextmanager
    def get_session(self):
        """Get PostgreSQL session context manager."""
        if not self.SessionLocal:
            raise RuntimeError("PostgreSQL session not initialized. Call connect() first.")
        
        session = self.SessionLocal()
        try:
            yield session
        finally:
            session.close()
    
    def create_tables(self) -> bool:
        """Create database tables if they don't exist."""
        try:
            with self.engine.connect() as conn:
                # Create patients table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS patients (
                        patient_id VARCHAR(50) PRIMARY KEY,
                        age INTEGER,
                        gender VARCHAR(10),
                        ethnicity VARCHAR(50),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                
                # Create clinical_notes table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS clinical_notes (
                        note_id VARCHAR(50) PRIMARY KEY,
                        patient_id VARCHAR(50) REFERENCES patients(patient_id),
                        note_type VARCHAR(50),
                        content TEXT,
                        timestamp TIMESTAMP,
                        provider VARCHAR(100),
                        department VARCHAR(50),
                        extracted_symptoms TEXT[],
                        extracted_diseases TEXT[],
                        extracted_medications TEXT[],
                        extracted_procedures TEXT[]
                    )
                """))
                
                # Create lab_results table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS lab_results (
                        lab_id VARCHAR(50) PRIMARY KEY,
                        patient_id VARCHAR(50) REFERENCES patients(patient_id),
                        test_name VARCHAR(100),
                        test_value VARCHAR(100),
                        unit VARCHAR(20),
                        reference_range VARCHAR(50),
                        abnormal_flag VARCHAR(10),
                        timestamp TIMESTAMP,
                        lab_name VARCHAR(100)
                    )
                """))
                
                # Create medications table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS medications (
                        medication_id VARCHAR(50) PRIMARY KEY,
                        patient_id VARCHAR(50) REFERENCES patients(patient_id),
                        drug_name VARCHAR(100),
                        generic_name VARCHAR(100),
                        dosage VARCHAR(50),
                        frequency VARCHAR(50),
                        start_date TIMESTAMP,
                        end_date TIMESTAMP,
                        indication VARCHAR(200),
                        rxnorm_id VARCHAR(20),
                        atc_code VARCHAR(20)
                    )
                """))
                
                # Create diagnoses table
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS diagnoses (
                        diagnosis_id VARCHAR(50) PRIMARY KEY,
                        patient_id VARCHAR(50) REFERENCES patients(patient_id),
                        disease_name VARCHAR(200),
                        icd10_code VARCHAR(10),
                        icd9_code VARCHAR(10),
                        diagnosis_date TIMESTAMP,
                        confidence VARCHAR(20),
                        status VARCHAR(20) DEFAULT 'active',
                        ordo_id VARCHAR(20),
                        mondo_id VARCHAR(20)
                    )
                """))
                
                # Create indexes for better performance
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_patients_id ON patients(patient_id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_notes_patient ON clinical_notes(patient_id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_notes_timestamp ON clinical_notes(timestamp)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_lab_patient ON lab_results(patient_id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_lab_timestamp ON lab_results(timestamp)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_med_patient ON medications(patient_id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_diag_patient ON diagnoses(patient_id)"))
                
                conn.commit()
                logger.info("Successfully created PostgreSQL tables")
                return True
        except SQLAlchemyError as e:
            logger.error(f"Failed to create tables: {e}")
            return False
    
    def insert_patient(self, patient: Patient) -> bool:
        """Insert a patient record."""
        try:
            with self.get_session() as session:
                query = text("""
                    INSERT INTO patients (patient_id, age, gender, ethnicity, created_at, updated_at)
                    VALUES (:patient_id, :age, :gender, :ethnicity, :created_at, :updated_at)
                    ON CONFLICT (patient_id) DO UPDATE SET
                        age = EXCLUDED.age,
                        gender = EXCLUDED.gender,
                        ethnicity = EXCLUDED.ethnicity,
                        updated_at = EXCLUDED.updated_at
                """)
                
                session.execute(query, {
                    "patient_id": patient.patient_id,
                    "age": patient.age,
                    "gender": patient.gender,
                    "ethnicity": patient.ethnicity,
                    "created_at": patient.created_at,
                    "updated_at": patient.updated_at
                })
                session.commit()
                return True
        except SQLAlchemyError as e:
            logger.error(f"Failed to insert patient {patient.patient_id}: {e}")
            return False
    
    def insert_clinical_note(self, note: ClinicalNote) -> bool:
        """Insert a clinical note record."""
        try:
            with self.get_session() as session:
                query = text("""
                    INSERT INTO clinical_notes (
                        note_id, patient_id, note_type, content, timestamp,
                        provider, department, extracted_symptoms, extracted_diseases,
                        extracted_medications, extracted_procedures
                    )
                    VALUES (
                        :note_id, :patient_id, :note_type, :content, :timestamp,
                        :provider, :department, :extracted_symptoms, :extracted_diseases,
                        :extracted_medications, :extracted_procedures
                    )
                    ON CONFLICT (note_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        extracted_symptoms = EXCLUDED.extracted_symptoms,
                        extracted_diseases = EXCLUDED.extracted_diseases,
                        extracted_medications = EXCLUDED.extracted_medications,
                        extracted_procedures = EXCLUDED.extracted_procedures
                """)
                
                session.execute(query, {
                    "note_id": note.note_id,
                    "patient_id": note.patient_id,
                    "note_type": note.note_type,
                    "content": note.content,
                    "timestamp": note.timestamp,
                    "provider": note.provider,
                    "department": note.department,
                    "extracted_symptoms": note.extracted_symptoms,
                    "extracted_diseases": note.extracted_diseases,
                    "extracted_medications": note.extracted_medications,
                    "extracted_procedures": note.extracted_procedures
                })
                session.commit()
                return True
        except SQLAlchemyError as e:
            logger.error(f"Failed to insert clinical note {note.note_id}: {e}")
            return False
    
    def get_patient_lab_results(self, patient_id: str, test_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get lab results for a specific patient."""
        try:
            with self.get_session() as session:
                if test_name:
                    query = text("""
                        SELECT * FROM lab_results 
                        WHERE patient_id = :patient_id AND test_name = :test_name
                        ORDER BY timestamp DESC
                    """)
                    result = session.execute(query, {"patient_id": patient_id, "test_name": test_name})
                else:
                    query = text("""
                        SELECT * FROM lab_results 
                        WHERE patient_id = :patient_id
                        ORDER BY timestamp DESC
                    """)
                    result = session.execute(query, {"patient_id": patient_id})
                
                lab_results = []
                for row in result:
                    lab_results.append({
                        "lab_id": row.lab_id,
                        "patient_id": row.patient_id,
                        "test_name": row.test_name,
                        "test_value": row.test_value,
                        "unit": row.unit,
                        "reference_range": row.reference_range,
                        "abnormal_flag": row.abnormal_flag,
                        "timestamp": row.timestamp,
                        "lab_name": row.lab_name
                    })
                
                return lab_results
        except SQLAlchemyError as e:
            logger.error(f"Failed to get lab results for patient {patient_id}: {e}")
            return []
    
    def get_patient_medications(self, patient_id: str) -> List[Dict[str, Any]]:
        """Get medications for a specific patient."""
        try:
            with self.get_session() as session:
                query = text("""
                    SELECT * FROM medications 
                    WHERE patient_id = :patient_id
                    ORDER BY start_date DESC
                """)
                result = session.execute(query, {"patient_id": patient_id})
                
                medications = []
                for row in result:
                    medications.append({
                        "medication_id": row.medication_id,
                        "patient_id": row.patient_id,
                        "drug_name": row.drug_name,
                        "generic_name": row.generic_name,
                        "dosage": row.dosage,
                        "frequency": row.frequency,
                        "start_date": row.start_date,
                        "end_date": row.end_date,
                        "indication": row.indication,
                        "rxnorm_id": row.rxnorm_id,
                        "atc_code": row.atc_code
                    })
                
                return medications
        except SQLAlchemyError as e:
            logger.error(f"Failed to get medications for patient {patient_id}: {e}")
            return []
    
    def get_patient_diagnoses(self, patient_id: str) -> List[Dict[str, Any]]:
        """Get diagnoses for a specific patient."""
        try:
            with self.get_session() as session:
                query = text("""
                    SELECT * FROM diagnoses 
                    WHERE patient_id = :patient_id
                    ORDER BY diagnosis_date DESC
                """)
                result = session.execute(query, {"patient_id": patient_id})
                
                diagnoses = []
                for row in result:
                    diagnoses.append({
                        "diagnosis_id": row.diagnosis_id,
                        "patient_id": row.patient_id,
                        "disease_name": row.disease_name,
                        "icd10_code": row.icd10_code,
                        "icd9_code": row.icd9_code,
                        "diagnosis_date": row.diagnosis_date,
                        "confidence": row.confidence,
                        "status": row.status,
                        "ordo_id": row.ordo_id,
                        "mondo_id": row.mondo_id
                    })
                
                return diagnoses
        except SQLAlchemyError as e:
            logger.error(f"Failed to get diagnoses for patient {patient_id}: {e}")
            return []
    
    def execute_custom_query(self, query: str, parameters: Dict[str, Any] = None) -> pd.DataFrame:
        """Execute a custom SQL query and return results as DataFrame."""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query), parameters or {})
                df = pd.DataFrame(result.fetchall(), columns=result.keys())
                return df
        except SQLAlchemyError as e:
            logger.error(f"Failed to execute custom query: {e}")
            return pd.DataFrame()
    
    def get_patient_summary(self, patient_id: str) -> Dict[str, Any]:
        """Get a comprehensive summary for a patient."""
        try:
            # Get basic patient info
            with self.get_session() as session:
                patient_query = text("SELECT * FROM patients WHERE patient_id = :patient_id")
                patient_result = session.execute(patient_query, {"patient_id": patient_id})
                patient_row = patient_result.fetchone()
                
                if not patient_row:
                    return {"error": "Patient not found"}
                
                # Get counts
                counts_query = text("""
                    SELECT 
                        (SELECT COUNT(*) FROM clinical_notes WHERE patient_id = :patient_id) as note_count,
                        (SELECT COUNT(*) FROM lab_results WHERE patient_id = :patient_id) as lab_count,
                        (SELECT COUNT(*) FROM medications WHERE patient_id = :patient_id) as medication_count,
                        (SELECT COUNT(*) FROM diagnoses WHERE patient_id = :patient_id) as diagnosis_count
                """)
                counts_result = session.execute(counts_query, {"patient_id": patient_id})
                counts_row = counts_result.fetchone()
                
                return {
                    "patient_id": patient_row.patient_id,
                    "age": patient_row.age,
                    "gender": patient_row.gender,
                    "ethnicity": patient_row.ethnicity,
                    "created_at": patient_row.created_at,
                    "note_count": counts_row.note_count,
                    "lab_count": counts_row.lab_count,
                    "medication_count": counts_row.medication_count,
                    "diagnosis_count": counts_row.diagnosis_count
                }
        except SQLAlchemyError as e:
            logger.error(f"Failed to get patient summary for {patient_id}: {e}")
            return {"error": str(e)}


# Global PostgreSQL client instance
postgres_client = PostgresClient()
