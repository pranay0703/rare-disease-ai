"""Ontology processing module for HPO and ORDO."""

import logging
import pandas as pd
from typing import List, Dict, Any, Optional
from pathlib import Path
import requests
import xml.etree.ElementTree as ET
from datetime import datetime

from ..config import settings
from ..models.knowledge_models import Phenotype, Disease, Gene, OntologyTerm

logger = logging.getLogger(__name__)


class OntologyProcessor:
    """Processor for medical ontologies (HPO, ORDO)."""
    
    def __init__(self, hpo_path: str = None, ordo_path: str = None):
        """Initialize ontology processor."""
        self.hpo_path = Path(hpo_path or settings.hpo_data_path)
        self.ordo_path = Path(ordo_path or settings.ordo_data_path)
        self.processed_ontologies = {}
        
    def download_hpo(self) -> bool:
        """Download HPO ontology files."""
        try:
            self.hpo_path.mkdir(parents=True, exist_ok=True)
            
            # Download HPO OBO file
            hpo_url = "https://raw.githubusercontent.com/obophenotype/human-phenotype-ontology/master/hp.obo"
            response = requests.get(hpo_url)
            response.raise_for_status()
            
            hpo_file = self.hpo_path / "hp.obo"
            with open(hpo_file, 'w', encoding='utf-8') as f:
                f.write(response.text)
            
            logger.info(f"Downloaded HPO ontology to {hpo_file}")
            return True
        except Exception as e:
            logger.error(f"Failed to download HPO: {e}")
            return False
    
    def download_ordo(self) -> bool:
        """Download ORDO ontology files."""
        try:
            self.ordo_path.mkdir(parents=True, exist_ok=True)
            
            # Download ORDO OBO file
            ordo_url = "https://raw.githubusercontent.com/obophenotype/human-phenotype-ontology/master/hp.obo"
            response = requests.get(ordo_url)
            response.raise_for_status()
            
            ordo_file = self.ordo_path / "ordo.obo"
            with open(ordo_file, 'w', encoding='utf-8') as f:
                f.write(response.text)
            
            logger.info(f"Downloaded ORDO ontology to {ordo_file}")
            return True
        except Exception as e:
            logger.error(f"Failed to download ORDO: {e}")
            return False
    
    def parse_obo_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Parse OBO file and extract terms."""
        try:
            terms = []
            current_term = {}
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    
                    if line == "[Term]":
                        if current_term:
                            terms.append(current_term)
                        current_term = {}
                    elif line == "[Typedef]":
                        if current_term:
                            terms.append(current_term)
                        current_term = None
                    elif line and current_term is not None:
                        if ': ' in line:
                            key, value = line.split(': ', 1)
                            if key in current_term:
                                if not isinstance(current_term[key], list):
                                    current_term[key] = [current_term[key]]
                                current_term[key].append(value)
                            else:
                                current_term[key] = value
            
            # Add the last term
            if current_term:
                terms.append(current_term)
            
            logger.info(f"Parsed {len(terms)} terms from {file_path}")
            return terms
        except Exception as e:
            logger.error(f"Failed to parse OBO file {file_path}: {e}")
            return []
    
    def process_hpo_terms(self) -> List[Phenotype]:
        """Process HPO terms into Phenotype objects."""
        try:
            hpo_file = self.hpo_path / "hp.obo"
            if not hpo_file.exists():
                logger.error(f"HPO file not found: {hpo_file}")
                return []
            
            terms = self.parse_obo_file(hpo_file)
            phenotypes = []
            
            for term in terms:
                if not term.get('id') or not term.get('name'):
                    continue
                
                # Extract synonyms
                synonyms = []
                if 'synonym' in term:
                    if isinstance(term['synonym'], list):
                        synonyms = [syn.split('"')[1] for syn in term['synonym'] if '"' in syn]
                    else:
                        synonyms = [term['synonym'].split('"')[1]] if '"' in term['synonym'] else []
                
                # Extract parent terms
                parents = []
                if 'is_a' in term:
                    if isinstance(term['is_a'], list):
                        parents = [p.split('!')[0].strip() for p in term['is_a']]
                    else:
                        parents = [term['is_a'].split('!')[0].strip()]
                
                phenotype = Phenotype(
                    term_id=term['id'],
                    hpo_id=term['id'],
                    name=term['name'],
                    definition=term.get('def', ''),
                    synonyms=synonyms,
                    ontology='HPO',
                    is_obsolete=term.get('is_obsolete') == 'true',
                    parent_phenotypes=parents,
                    category=term.get('namespace', ''),
                    frequency=term.get('frequency', ''),
                    severity=term.get('severity', ''),
                    age_of_onset=term.get('age_of_onset', ''),
                    inheritance_pattern=term.get('inheritance_pattern', '')
                )
                phenotypes.append(phenotype)
            
            logger.info(f"Processed {len(phenotypes)} HPO phenotypes")
            return phenotypes
        except Exception as e:
            logger.error(f"Failed to process HPO terms: {e}")
            return []
    
    def process_ordo_terms(self) -> List[Disease]:
        """Process ORDO terms into Disease objects."""
        try:
            ordo_file = self.ordo_path / "ordo.obo"
            if not ordo_file.exists():
                logger.error(f"ORDO file not found: {ordo_file}")
                return []
            
            terms = self.parse_obo_file(ordo_file)
            diseases = []
            
            for term in terms:
                if not term.get('id') or not term.get('name'):
                    continue
                
                # Extract synonyms
                synonyms = []
                if 'synonym' in term:
                    if isinstance(term['synonym'], list):
                        synonyms = [syn.split('"')[1] for syn in term['synonym'] if '"' in syn]
                    else:
                        synonyms = [term['synonym'].split('"')[1]] if '"' in term['synonym'] else []
                
                # Extract ICD codes
                icd10_code = None
                icd9_code = None
                if 'xref' in term:
                    xrefs = term['xref'] if isinstance(term['xref'], list) else [term['xref']]
                    for xref in xrefs:
                        if xref.startswith('ICD10:'):
                            icd10_code = xref.split(':')[1]
                        elif xref.startswith('ICD9:'):
                            icd9_code = xref.split(':')[1]
                
                disease = Disease(
                    term_id=term['id'],
                    ordo_id=term['id'],
                    name=term['name'],
                    definition=term.get('def', ''),
                    synonyms=synonyms,
                    ontology='ORDO',
                    is_obsolete=term.get('is_obsolete') == 'true',
                    icd10_code=icd10_code,
                    icd9_code=icd9_code,
                    category=term.get('namespace', ''),
                    prevalence=term.get('prevalence', ''),
                    inheritance=term.get('inheritance', ''),
                    age_of_onset=term.get('age_of_onset', ''),
                    is_rare=True,  # ORDO is specifically for rare diseases
                    orphanet_number=term.get('xref', '').split('Orphanet:')[1] if 'Orphanet:' in str(term.get('xref', '')) else None
                )
                diseases.append(disease)
            
            logger.info(f"Processed {len(diseases)} ORDO diseases")
            return diseases
        except Exception as e:
            logger.error(f"Failed to process ORDO terms: {e}")
            return []
    
    def create_phenotype_disease_mappings(self, phenotypes: List[Phenotype], 
                                        diseases: List[Disease]) -> List[Dict[str, str]]:
        """Create mappings between phenotypes and diseases."""
        try:
            mappings = []
            
            # This is a simplified mapping - in practice, you'd use more sophisticated
            # methods to establish phenotype-disease relationships
            for phenotype in phenotypes[:100]:  # Limit for demo
                for disease in diseases[:100]:  # Limit for demo
                    # Simple keyword matching for demonstration
                    if any(keyword in disease.name.lower() for keyword in phenotype.name.lower().split()):
                        mappings.append({
                            'phenotype_id': phenotype.hpo_id,
                            'disease_id': disease.ordo_id,
                            'relationship_type': 'ASSOCIATED_WITH',
                            'confidence': 0.5
                        })
            
            logger.info(f"Created {len(mappings)} phenotype-disease mappings")
            return mappings
        except Exception as e:
            logger.error(f"Failed to create phenotype-disease mappings: {e}")
            return []
    
    def process_all_ontologies(self) -> Dict[str, List]:
        """Process all ontologies."""
        logger.info("Starting ontology processing...")
        
        # Download ontologies if not present
        if not (self.hpo_path / "hp.obo").exists():
            self.download_hpo()
        if not (self.ordo_path / "ordo.obo").exists():
            self.download_ordo()
        
        # Process ontologies
        phenotypes = self.process_hpo_terms()
        diseases = self.process_ordo_terms()
        
        # Create mappings
        mappings = self.create_phenotype_disease_mappings(phenotypes, diseases)
        
        self.processed_ontologies = {
            'phenotypes': phenotypes,
            'diseases': diseases,
            'mappings': mappings
        }
        
        total_terms = len(phenotypes) + len(diseases)
        logger.info(f"Completed ontology processing. Total terms: {total_terms}")
        
        return self.processed_ontologies
    
    def get_ontology_summary(self) -> Dict[str, Any]:
        """Get summary statistics of processed ontologies."""
        if not self.processed_ontologies:
            return {"error": "No ontologies processed yet"}
        
        summary = {}
        for ontology_type, terms in self.processed_ontologies.items():
            if ontology_type == 'mappings':
                summary[ontology_type] = {
                    "count": len(terms),
                    "sample": terms[:3] if terms else []
                }
            else:
                summary[ontology_type] = {
                    "count": len(terms),
                    "sample_names": [term.name for term in terms[:5]]
                }
        
        return summary
    
    def save_processed_ontologies(self, output_path: str) -> bool:
        """Save processed ontologies to files."""
        try:
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            for ontology_type, terms in self.processed_ontologies.items():
                if terms:
                    if ontology_type == 'mappings':
                        # Save mappings as CSV
                        df = pd.DataFrame(terms)
                        output_file = output_dir / f"{ontology_type}.csv"
                        df.to_csv(output_file, index=False)
                    else:
                        # Save ontology terms as CSV
                        df = pd.DataFrame([term.dict() for term in terms])
                        output_file = output_dir / f"{ontology_type}.csv"
                        df.to_csv(output_file, index=False)
                    
                    logger.info(f"Saved {len(terms)} {ontology_type} to {output_file}")
            
            return True
        except Exception as e:
            logger.error(f"Failed to save processed ontologies: {e}")
            return False
