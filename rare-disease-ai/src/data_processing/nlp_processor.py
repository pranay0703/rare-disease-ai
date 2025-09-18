"""NLP processing module for clinical text analysis."""

import logging
import spacy
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import re
from datetime import datetime

from ..config import settings
from ..models.clinical_models import ClinicalNote

logger = logging.getLogger(__name__)


class NLPProcessor:
    """NLP processor for clinical text analysis."""
    
    def __init__(self, model_name: str = "en_core_sci_sm"):
        """Initialize NLP processor."""
        self.model_name = model_name
        self.nlp = None
        self.medical_entities = set()
        self.symptom_keywords = set()
        self.disease_keywords = set()
        self.medication_keywords = set()
        
        # Initialize medical terminology
        self._initialize_medical_terminology()
    
    def _initialize_medical_terminology(self):
        """Initialize medical terminology sets."""
        # Common symptom keywords
        self.symptom_keywords = {
            'pain', 'fever', 'headache', 'nausea', 'vomiting', 'diarrhea', 'constipation',
            'fatigue', 'weakness', 'dizziness', 'shortness of breath', 'chest pain',
            'abdominal pain', 'back pain', 'joint pain', 'muscle pain', 'swelling',
            'rash', 'itching', 'numbness', 'tingling', 'seizure', 'confusion',
            'memory loss', 'difficulty walking', 'tremor', 'ataxia', 'nystagmus',
            'hearing loss', 'vision loss', 'blindness', 'deafness', 'speech difficulty'
        }
        
        # Common disease keywords
        self.disease_keywords = {
            'diabetes', 'hypertension', 'cancer', 'tumor', 'infection', 'pneumonia',
            'stroke', 'heart attack', 'myocardial infarction', 'arrhythmia',
            'asthma', 'copd', 'kidney disease', 'liver disease', 'hepatitis',
            'alzheimer', 'parkinson', 'epilepsy', 'migraine', 'depression',
            'anxiety', 'bipolar', 'schizophrenia', 'autism', 'adhd'
        }
        
        # Common medication keywords
        self.medication_keywords = {
            'aspirin', 'ibuprofen', 'acetaminophen', 'morphine', 'fentanyl',
            'insulin', 'metformin', 'lisinopril', 'amlodipine', 'atorvastatin',
            'warfarin', 'heparin', 'prednisone', 'methotrexate', 'cyclophosphamide',
            'antibiotic', 'penicillin', 'amoxicillin', 'cephalexin', 'ciprofloxacin'
        }
    
    def load_model(self) -> bool:
        """Load the NLP model."""
        try:
            self.nlp = spacy.load(self.model_name)
            logger.info(f"Loaded NLP model: {self.model_name}")
            return True
        except OSError:
            logger.warning(f"Model {self.model_name} not found. Installing...")
            try:
                spacy.cli.download(self.model_name)
                self.nlp = spacy.load(self.model_name)
                logger.info(f"Successfully installed and loaded model: {self.model_name}")
                return True
            except Exception as e:
                logger.error(f"Failed to install model {self.model_name}: {e}")
                return False
        except Exception as e:
            logger.error(f"Failed to load NLP model: {e}")
            return False
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract medical entities from text."""
        if not self.nlp:
            if not self.load_model():
                return {"symptoms": [], "diseases": [], "medications": [], "procedures": []}
        
        try:
            doc = self.nlp(text)
            
            entities = {
                "symptoms": [],
                "diseases": [],
                "medications": [],
                "procedures": []
            }
            
            # Extract named entities
            for ent in doc.ents:
                entity_text = ent.text.lower()
                entity_label = ent.label_
                
                if entity_label in ["DISEASE", "SYMPTOM", "SIGN"]:
                    if any(keyword in entity_text for keyword in self.symptom_keywords):
                        entities["symptoms"].append(ent.text)
                    elif any(keyword in entity_text for keyword in self.disease_keywords):
                        entities["diseases"].append(ent.text)
                elif entity_label in ["CHEMICAL", "DRUG"]:
                    entities["medications"].append(ent.text)
                elif entity_label in ["PROCEDURE", "TREATMENT"]:
                    entities["procedures"].append(ent.text)
            
            # Additional keyword-based extraction
            text_lower = text.lower()
            for keyword in self.symptom_keywords:
                if keyword in text_lower:
                    # Find the actual text with proper case
                    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                    matches = pattern.findall(text)
                    entities["symptoms"].extend(matches)
            
            for keyword in self.disease_keywords:
                if keyword in text_lower:
                    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                    matches = pattern.findall(text)
                    entities["diseases"].extend(matches)
            
            for keyword in self.medication_keywords:
                if keyword in text_lower:
                    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                    matches = pattern.findall(text)
                    entities["medications"].extend(matches)
            
            # Remove duplicates and empty strings
            for key in entities:
                entities[key] = list(set([e for e in entities[key] if e.strip()]))
            
            return entities
        except Exception as e:
            logger.error(f"Failed to extract entities: {e}")
            return {"symptoms": [], "diseases": [], "medications": [], "procedures": []}
    
    def process_clinical_note(self, note: ClinicalNote) -> ClinicalNote:
        """Process a clinical note to extract entities."""
        try:
            entities = self.extract_entities(note.content)
            
            # Update the note with extracted entities
            note.extracted_symptoms = entities["symptoms"]
            note.extracted_diseases = entities["diseases"]
            note.extracted_medications = entities["medications"]
            note.extracted_procedures = entities["procedures"]
            
            return note
        except Exception as e:
            logger.error(f"Failed to process clinical note {note.note_id}: {e}")
            return note
    
    def process_notes_batch(self, notes: List[ClinicalNote]) -> List[ClinicalNote]:
        """Process a batch of clinical notes."""
        if not self.nlp:
            if not self.load_model():
                logger.error("Failed to load NLP model")
                return notes
        
        processed_notes = []
        for i, note in enumerate(notes):
            try:
                processed_note = self.process_clinical_note(note)
                processed_notes.append(processed_note)
                
                if (i + 1) % 100 == 0:
                    logger.info(f"Processed {i + 1}/{len(notes)} notes")
            except Exception as e:
                logger.error(f"Failed to process note {note.note_id}: {e}")
                processed_notes.append(note)  # Add original note if processing fails
        
        logger.info(f"Completed processing {len(processed_notes)} notes")
        return processed_notes
    
    def extract_medical_concepts(self, text: str) -> List[Dict[str, Any]]:
        """Extract medical concepts with confidence scores."""
        if not self.nlp:
            if not self.load_model():
                return []
        
        try:
            doc = self.nlp(text)
            concepts = []
            
            for ent in doc.ents:
                concept = {
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "confidence": 0.8,  # Placeholder confidence
                    "category": self._categorize_entity(ent.text, ent.label_)
                }
                concepts.append(concept)
            
            return concepts
        except Exception as e:
            logger.error(f"Failed to extract medical concepts: {e}")
            return []
    
    def _categorize_entity(self, text: str, label: str) -> str:
        """Categorize an entity based on its text and label."""
        text_lower = text.lower()
        
        if label in ["DISEASE", "SYMPTOM", "SIGN"]:
            if any(keyword in text_lower for keyword in self.symptom_keywords):
                return "symptom"
            elif any(keyword in text_lower for keyword in self.disease_keywords):
                return "disease"
            else:
                return "medical_condition"
        elif label in ["CHEMICAL", "DRUG"]:
            return "medication"
        elif label in ["PROCEDURE", "TREATMENT"]:
            return "procedure"
        else:
            return "other"
    
    def get_entity_statistics(self, notes: List[ClinicalNote]) -> Dict[str, Any]:
        """Get statistics about extracted entities."""
        try:
            all_symptoms = []
            all_diseases = []
            all_medications = []
            all_procedures = []
            
            for note in notes:
                all_symptoms.extend(note.extracted_symptoms)
                all_diseases.extend(note.extracted_diseases)
                all_medications.extend(note.extracted_medications)
                all_procedures.extend(note.extracted_procedures)
            
            # Count unique entities
            unique_symptoms = len(set(all_symptoms))
            unique_diseases = len(set(all_diseases))
            unique_medications = len(set(all_medications))
            unique_procedures = len(set(all_procedures))
            
            # Get most common entities
            from collections import Counter
            symptom_counts = Counter(all_symptoms)
            disease_counts = Counter(all_diseases)
            medication_counts = Counter(all_medications)
            procedure_counts = Counter(all_procedures)
            
            return {
                "total_notes": len(notes),
                "total_entities": {
                    "symptoms": len(all_symptoms),
                    "diseases": len(all_diseases),
                    "medications": len(all_medications),
                    "procedures": len(all_procedures)
                },
                "unique_entities": {
                    "symptoms": unique_symptoms,
                    "diseases": unique_diseases,
                    "medications": unique_medications,
                    "procedures": unique_procedures
                },
                "most_common": {
                    "symptoms": dict(symptom_counts.most_common(10)),
                    "diseases": dict(disease_counts.most_common(10)),
                    "medications": dict(medication_counts.most_common(10)),
                    "procedures": dict(procedure_counts.most_common(10))
                }
            }
        except Exception as e:
            logger.error(f"Failed to get entity statistics: {e}")
            return {}
    
    def create_entity_mappings(self, notes: List[ClinicalNote]) -> Dict[str, List[str]]:
        """Create mappings between entities and their variations."""
        try:
            entity_mappings = {
                "symptom_variations": {},
                "disease_variations": {},
                "medication_variations": {}
            }
            
            # Group similar entities
            all_symptoms = set()
            all_diseases = set()
            all_medications = set()
            
            for note in notes:
                all_symptoms.update(note.extracted_symptoms)
                all_diseases.update(note.extracted_diseases)
                all_medications.update(note.extracted_medications)
            
            # Simple similarity grouping (in practice, use more sophisticated methods)
            for symptom in all_symptoms:
                variations = [s for s in all_symptoms if self._is_similar(symptom, s)]
                if len(variations) > 1:
                    entity_mappings["symptom_variations"][symptom] = variations
            
            for disease in all_diseases:
                variations = [d for d in all_diseases if self._is_similar(disease, d)]
                if len(variations) > 1:
                    entity_mappings["disease_variations"][disease] = variations
            
            for medication in all_medications:
                variations = [m for m in all_medications if self._is_similar(medication, m)]
                if len(variations) > 1:
                    entity_mappings["medication_variations"][medication] = variations
            
            return entity_mappings
        except Exception as e:
            logger.error(f"Failed to create entity mappings: {e}")
            return {}
    
    def _is_similar(self, text1: str, text2: str, threshold: float = 0.8) -> bool:
        """Check if two texts are similar using simple string matching."""
        try:
            # Simple similarity check - in practice, use more sophisticated methods
            text1_lower = text1.lower()
            text2_lower = text2.lower()
            
            # Check if one is contained in the other
            if text1_lower in text2_lower or text2_lower in text1_lower:
                return True
            
            # Check word overlap
            words1 = set(text1_lower.split())
            words2 = set(text2_lower.split())
            
            if len(words1) == 0 or len(words2) == 0:
                return False
            
            overlap = len(words1.intersection(words2))
            similarity = overlap / max(len(words1), len(words2))
            
            return similarity >= threshold
        except Exception:
            return False
