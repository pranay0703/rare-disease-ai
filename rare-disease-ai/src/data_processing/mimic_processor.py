"""MIMIC-IV data processing module."""

import logging
import pandas as pd
from typing import List, Dict, Any, Optional
from pathlib import Path
import os

from ..config import settings
from ..models.clinical_models import Patient, ClinicalNote, LabResult, Medication, Diagnosis

logger = logging.getLogger(__name__)


class MIMICProcessor:
    """Processor for MIMIC-IV dataset."""
    
    def __init__(self, data_path: str = None):
        """Initialize MIMIC processor."""
        self.data_path = Path(data_path or settings.mimic_data_path)
        self.processed_data = {}
        
    def load_patients(self) -> pd.DataFrame:
        """Load patient data from MIMIC-IV."""
        try:
            patients_file = self.data_path / "hosp" / "patients.csv"
            if not patients_file.exists():
                logger.error(f"Patients file not found: {patients_file}")
                return pd.DataFrame()
            
            df = pd.read_csv(patients_file)
            logger.info(f"Loaded {len(df)} patients from MIMIC-IV")
            return df
        except Exception as e:
            logger.error(f"Failed to load patients: {e}")
            return pd.DataFrame()
    
    def load_clinical_notes(self) -> pd.DataFrame:
        """Load clinical notes from MIMIC-IV."""
        try:
            notes_file = self.data_path / "hosp" / "noteevents.csv"
            if not notes_file.exists():
                logger.error(f"Notes file not found: {notes_file}")
                return pd.DataFrame()
            
            # Load only a subset for initial processing
            df = pd.read_csv(notes_file, nrows=10000)  # Adjust as needed
            logger.info(f"Loaded {len(df)} clinical notes from MIMIC-IV")
            return df
        except Exception as e:
            logger.error(f"Failed to load clinical notes: {e}")
            return pd.DataFrame()
    
    def load_lab_results(self) -> pd.DataFrame:
        """Load laboratory results from MIMIC-IV."""
        try:
            lab_file = self.data_path / "hosp" / "labevents.csv"
            if not lab_file.exists():
                logger.error(f"Lab results file not found: {lab_file}")
                return pd.DataFrame()
            
            # Load only a subset for initial processing
            df = pd.read_csv(lab_file, nrows=50000)  # Adjust as needed
            logger.info(f"Loaded {len(df)} lab results from MIMIC-IV")
            return df
        except Exception as e:
            logger.error(f"Failed to load lab results: {e}")
            return pd.DataFrame()
    
    def load_medications(self) -> pd.DataFrame:
        """Load medication data from MIMIC-IV."""
        try:
            med_file = self.data_path / "hosp" / "prescriptions.csv"
            if not med_file.exists():
                logger.error(f"Medications file not found: {med_file}")
                return pd.DataFrame()
            
            df = pd.read_csv(med_file)
            logger.info(f"Loaded {len(df)} medication records from MIMIC-IV")
            return df
        except Exception as e:
            logger.error(f"Failed to load medications: {e}")
            return pd.DataFrame()
    
    def load_diagnoses(self) -> pd.DataFrame:
        """Load diagnosis data from MIMIC-IV."""
        try:
            diag_file = self.data_path / "hosp" / "diagnoses_icd.csv"
            if not diag_file.exists():
                logger.error(f"Diagnoses file not found: {diag_file}")
                return pd.DataFrame()
            
            df = pd.read_csv(diag_file)
            logger.info(f"Loaded {len(df)} diagnosis records from MIMIC-IV")
            return df
        except Exception as e:
            logger.error(f"Failed to load diagnoses: {e}")
            return pd.DataFrame()
    
    def process_patients(self) -> List[Patient]:
        """Process patient data into Patient objects."""
        try:
            df = self.load_patients()
            if df.empty:
                return []
            
            patients = []
            for _, row in df.iterrows():
                patient = Patient(
                    patient_id=str(row['subject_id']),
                    age=row.get('anchor_age'),
                    gender=row.get('gender'),
                    ethnicity=row.get('race'),
                    created_at=pd.to_datetime(row.get('dod', pd.Timestamp.now())),
                    updated_at=pd.Timestamp.now()
                )
                patients.append(patient)
            
            logger.info(f"Processed {len(patients)} patients")
            return patients
        except Exception as e:
            logger.error(f"Failed to process patients: {e}")
            return []
    
    def process_clinical_notes(self) -> List[ClinicalNote]:
        """Process clinical notes into ClinicalNote objects."""
        try:
            df = self.load_clinical_notes()
            if df.empty:
                return []
            
            notes = []
            for _, row in df.iterrows():
                # Skip empty or invalid notes
                if pd.isna(row.get('text')) or str(row['text']).strip() == '':
                    continue
                
                note = ClinicalNote(
                    note_id=f"note_{row['note_id']}",
                    patient_id=str(row['subject_id']),
                    note_type=row.get('category', 'unknown'),
                    content=str(row['text']),
                    timestamp=pd.to_datetime(row.get('charttime', pd.Timestamp.now())),
                    provider=row.get('provider_id'),
                    department=row.get('storetime')  # Using storetime as department placeholder
                )
                notes.append(note)
            
            logger.info(f"Processed {len(notes)} clinical notes")
            return notes
        except Exception as e:
            logger.error(f"Failed to process clinical notes: {e}")
            return []
    
    def process_lab_results(self) -> List[LabResult]:
        """Process lab results into LabResult objects."""
        try:
            df = self.load_lab_results()
            if df.empty:
                return []
            
            lab_results = []
            for _, row in df.iterrows():
                # Skip invalid lab results
                if pd.isna(row.get('valuenum')) and pd.isna(row.get('value')):
                    continue
                
                lab_result = LabResult(
                    lab_id=f"lab_{row['labevent_id']}",
                    patient_id=str(row['subject_id']),
                    test_name=row.get('itemid', 'unknown'),
                    test_value=row.get('valuenum', row.get('value', '')),
                    unit=row.get('valueuom'),
                    reference_range=row.get('ref_range_lower', '') + '-' + str(row.get('ref_range_upper', '')),
                    abnormal_flag=row.get('flag'),
                    timestamp=pd.to_datetime(row.get('charttime', pd.Timestamp.now())),
                    lab_name=row.get('storetime')  # Using storetime as lab name placeholder
                )
                lab_results.append(lab_result)
            
            logger.info(f"Processed {len(lab_results)} lab results")
            return lab_results
        except Exception as e:
            logger.error(f"Failed to process lab results: {e}")
            return []
    
    def process_medications(self) -> List[Medication]:
        """Process medications into Medication objects."""
        try:
            df = self.load_medications()
            if df.empty:
                return []
            
            medications = []
            for _, row in df.iterrows():
                medication = Medication(
                    medication_id=f"med_{row['pharmacy_id']}",
                    patient_id=str(row['subject_id']),
                    drug_name=row.get('drug', 'unknown'),
                    generic_name=row.get('drug_name_generic'),
                    dosage=row.get('dose_val_rx'),
                    frequency=row.get('dose_unit_rx'),
                    start_date=pd.to_datetime(row.get('starttime', pd.Timestamp.now())),
                    end_date=pd.to_datetime(row.get('stoptime')) if not pd.isna(row.get('stoptime')) else None,
                    indication=row.get('indication'),
                    rxnorm_id=row.get('drug_code')
                )
                medications.append(medication)
            
            logger.info(f"Processed {len(medications)} medications")
            return medications
        except Exception as e:
            logger.error(f"Failed to process medications: {e}")
            return []
    
    def process_diagnoses(self) -> List[Diagnosis]:
        """Process diagnoses into Diagnosis objects."""
        try:
            df = self.load_diagnoses()
            if df.empty:
                return []
            
            diagnoses = []
            for _, row in df.iterrows():
                diagnosis = Diagnosis(
                    diagnosis_id=f"diag_{row['hadm_id']}_{row['seq_num']}",
                    patient_id=str(row['subject_id']),
                    disease_name=row.get('long_title', 'unknown'),
                    icd10_code=row.get('icd_code') if row.get('icd_version') == 10 else None,
                    icd9_code=row.get('icd_code') if row.get('icd_version') == 9 else None,
                    diagnosis_date=pd.to_datetime(row.get('charttime', pd.Timestamp.now())),
                    status='active'
                )
                diagnoses.append(diagnosis)
            
            logger.info(f"Processed {len(diagnoses)} diagnoses")
            return diagnoses
        except Exception as e:
            logger.error(f"Failed to process diagnoses: {e}")
            return []
    
    def process_all_data(self) -> Dict[str, List]:
        """Process all MIMIC-IV data."""
        logger.info("Starting MIMIC-IV data processing...")
        
        self.processed_data = {
            'patients': self.process_patients(),
            'clinical_notes': self.process_clinical_notes(),
            'lab_results': self.process_lab_results(),
            'medications': self.process_medications(),
            'diagnoses': self.process_diagnoses()
        }
        
        total_records = sum(len(records) for records in self.processed_data.values())
        logger.info(f"Completed MIMIC-IV data processing. Total records: {total_records}")
        
        return self.processed_data
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get summary statistics of processed data."""
        if not self.processed_data:
            return {"error": "No data processed yet"}
        
        summary = {}
        for data_type, records in self.processed_data.items():
            summary[data_type] = {
                "count": len(records),
                "sample_ids": [getattr(record, f"{data_type[:-1]}_id", "unknown") for record in records[:5]]
            }
        
        return summary
    
    def save_processed_data(self, output_path: str) -> bool:
        """Save processed data to files."""
        try:
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            for data_type, records in self.processed_data.items():
                if records:
                    # Convert to DataFrame and save
                    df = pd.DataFrame([record.dict() for record in records])
                    output_file = output_dir / f"{data_type}.csv"
                    df.to_csv(output_file, index=False)
                    logger.info(f"Saved {len(records)} {data_type} to {output_file}")
            
            return True
        except Exception as e:
            logger.error(f"Failed to save processed data: {e}")
            return False
