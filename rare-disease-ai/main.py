#!/usr/bin/env python3
"""
Main entry point for the Rare Disease AI system.

This script demonstrates the complete workflow of the hybrid Graph-RAG system
for rare disease diagnostics.
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_processing import MIMICProcessor, OntologyProcessor, NLPProcessor
from src.graph_construction import GraphBuilder, GraphQueries
from src.vector_db import VectorSetup, VectorQueries
from src.database import postgres_client
from src.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_databases():
    """Setup all databases."""
    logger.info("Setting up databases...")
    
    # Setup PostgreSQL
    if postgres_client.connect():
        logger.info("Connected to PostgreSQL")
        if postgres_client.create_tables():
            logger.info("Created PostgreSQL tables")
        else:
            logger.error("Failed to create PostgreSQL tables")
    else:
        logger.error("Failed to connect to PostgreSQL")
    
    # Setup Neo4j
    from src.database import neo4j_client
    if neo4j_client.connect():
        logger.info("Connected to Neo4j")
        if neo4j_client.create_indexes():
            logger.info("Created Neo4j indexes")
        else:
            logger.warning("Failed to create Neo4j indexes")
    else:
        logger.error("Failed to connect to Neo4j")
    
    # Setup Vector Database
    vector_setup = VectorSetup()
    if vector_setup.setup_complete_vector_database():
        logger.info("Setup vector database")
    else:
        logger.error("Failed to setup vector database")


def process_data():
    """Process all data sources."""
    logger.info("Processing data sources...")
    
    # Process MIMIC-IV data
    mimic_processor = MIMICProcessor()
    mimic_data = mimic_processor.process_all_data()
    
    # Process ontologies
    ontology_processor = OntologyProcessor()
    ontology_data = ontology_processor.process_all_ontologies()
    
    # Process clinical notes with NLP
    nlp_processor = NLPProcessor()
    if mimic_data.get('clinical_notes'):
        processed_notes = nlp_processor.process_notes_batch(mimic_data['clinical_notes'])
        mimic_data['clinical_notes'] = processed_notes
    
    return mimic_data, ontology_data


def build_knowledge_graph(mimic_data, ontology_data):
    """Build the knowledge graph."""
    logger.info("Building knowledge graph...")
    
    graph_builder = GraphBuilder()
    
    # Prepare data for graph construction
    patients = [{"patient_id": p.patient_id, "age": p.age, "gender": p.gender, "ethnicity": p.ethnicity} 
                for p in mimic_data.get('patients', [])]
    
    success = graph_builder.build_complete_graph(
        phenotypes=ontology_data.get('phenotypes', []),
        diseases=ontology_data.get('diseases', []),
        mappings=ontology_data.get('mappings', []),
        notes=mimic_data.get('clinical_notes', []),
        patients=patients
    )
    
    if success:
        stats = graph_builder.get_graph_statistics()
        logger.info(f"Knowledge graph built: {stats}")
    else:
        logger.error("Failed to build knowledge graph")
    
    return success


def demonstrate_queries():
    """Demonstrate various query capabilities."""
    logger.info("Demonstrating query capabilities...")
    
    # Graph queries
    graph_queries = GraphQueries()
    if graph_queries.connect():
        logger.info("Connected to graph database")
        
        # Search for diseases by symptoms
        symptoms = ["ataxia", "nystagmus", "hearing loss"]
        diseases = graph_queries.find_diseases_by_symptoms(symptoms)
        logger.info(f"Found {len(diseases)} diseases for symptoms: {symptoms}")
        
        for disease in diseases[:3]:  # Show first 3
            logger.info(f"  - {disease['disease_name']} (confidence: {disease['symptom_count']} symptoms)")
    
    # Vector queries
    vector_queries = VectorQueries()
    if vector_queries.connect():
        logger.info("Connected to vector database")
        
        # Search for documents about rare diseases
        results = vector_queries.search_similar_documents("rare disease diagnosis", top_k=5)
        logger.info(f"Found {len(results)} relevant documents")
        
        for result in results[:3]:  # Show first 3
            logger.info(f"  - {result.document.title} (similarity: {result.similarity_score:.3f})")
    
    # SQL queries
    if postgres_client.connect():
        logger.info("Connected to PostgreSQL")
        
        # Get patient summary (if we have data)
        # This would work with actual MIMIC data
        logger.info("PostgreSQL queries available for structured data")


def main():
    """Main function."""
    logger.info("Starting Rare Disease AI system...")
    
    try:
        # Setup databases
        setup_databases()
        
        # Process data (using sample data for demo)
        logger.info("Using sample data for demonstration...")
        
        # Build knowledge graph with sample data
        from src.data_processing.ontology_processor import OntologyProcessor
        from src.data_processing.mimic_processor import MIMICProcessor
        
        # Create sample data
        ontology_processor = OntologyProcessor()
        ontology_data = ontology_processor.process_all_ontologies()
        
        # Create sample clinical notes
        from src.models.clinical_models import ClinicalNote
        from datetime import datetime
        
        sample_notes = [
            ClinicalNote(
                note_id="note_1",
                patient_id="patient_1",
                note_type="discharge_summary",
                content="Patient presents with ataxia, nystagmus, and progressive hearing loss. Family history of similar symptoms. Genetic testing recommended.",
                timestamp=datetime.now(),
                extracted_symptoms=["ataxia", "nystagmus", "hearing loss"],
                extracted_diseases=["ataxia-telangiectasia"],
                extracted_medications=[],
                extracted_procedures=["genetic testing"]
            )
        ]
        
        # Build graph
        graph_builder = GraphBuilder()
        patients = [{"patient_id": "patient_1", "age": 25, "gender": "M", "ethnicity": "Caucasian"}]
        
        if graph_builder.build_complete_graph(
            phenotypes=ontology_data.get('phenotypes', [])[:100],  # Limit for demo
            diseases=ontology_data.get('diseases', [])[:100],      # Limit for demo
            mappings=ontology_data.get('mappings', [])[:50],       # Limit for demo
            notes=sample_notes,
            patients=patients
        ):
            logger.info("Knowledge graph built successfully")
        
        # Demonstrate queries
        demonstrate_queries()
        
        logger.info("Rare Disease AI system demonstration completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
