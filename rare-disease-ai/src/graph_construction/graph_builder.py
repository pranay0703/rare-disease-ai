"""Knowledge graph construction module."""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import uuid

from ..database.neo4j_client import neo4j_client
from ..models.knowledge_models import (
    KnowledgeGraphNode, KnowledgeGraphEdge, 
    Phenotype, Disease, Gene
)
from ..models.clinical_models import ClinicalNote

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Builder for constructing the medical knowledge graph."""
    
    def __init__(self):
        """Initialize graph builder."""
        self.neo4j = neo4j_client
        self.nodes_created = 0
        self.edges_created = 0
    
    def connect(self) -> bool:
        """Connect to Neo4j database."""
        return self.neo4j.connect()
    
    def create_phenotype_nodes(self, phenotypes: List[Phenotype]) -> bool:
        """Create phenotype nodes in the knowledge graph."""
        try:
            logger.info(f"Creating {len(phenotypes)} phenotype nodes...")
            
            for phenotype in phenotypes:
                node = KnowledgeGraphNode(
                    node_id=phenotype.hpo_id,
                    node_type="Phenotype",
                    properties={
                        "name": phenotype.name,
                        "definition": phenotype.definition,
                        "synonyms": phenotype.synonyms,
                        "category": phenotype.category,
                        "frequency": phenotype.frequency,
                        "severity": phenotype.severity,
                        "age_of_onset": phenotype.age_of_onset,
                        "inheritance_pattern": phenotype.inheritance_pattern,
                        "is_obsolete": phenotype.is_obsolete
                    },
                    source="HPO"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
                
                # Create parent-child relationships
                for parent_id in phenotype.parent_phenotypes:
                    edge = KnowledgeGraphEdge(
                        edge_id=f"{phenotype.hpo_id}_parent_{parent_id}",
                        source_node_id=parent_id,
                        target_node_id=phenotype.hpo_id,
                        relationship_type="IS_A",
                        properties={},
                        source="HPO",
                        confidence=1.0
                    )
                    if self.neo4j.create_edge(edge):
                        self.edges_created += 1
            
            logger.info(f"Successfully created {self.nodes_created} phenotype nodes")
            return True
        except Exception as e:
            logger.error(f"Failed to create phenotype nodes: {e}")
            return False
    
    def create_disease_nodes(self, diseases: List[Disease]) -> bool:
        """Create disease nodes in the knowledge graph."""
        try:
            logger.info(f"Creating {len(diseases)} disease nodes...")
            
            for disease in diseases:
                node = KnowledgeGraphNode(
                    node_id=disease.ordo_id,
                    node_type="Disease",
                    properties={
                        "name": disease.name,
                        "definition": disease.definition,
                        "synonyms": disease.synonyms,
                        "category": disease.category,
                        "prevalence": disease.prevalence,
                        "inheritance": disease.inheritance,
                        "age_of_onset": disease.age_of_onset,
                        "icd10_code": disease.icd10_code,
                        "icd9_code": disease.icd9_code,
                        "is_rare": disease.is_rare,
                        "orphanet_number": disease.orphanet_number,
                        "is_obsolete": disease.is_obsolete
                    },
                    source="ORDO"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
            
            logger.info(f"Successfully created {len(diseases)} disease nodes")
            return True
        except Exception as e:
            logger.error(f"Failed to create disease nodes: {e}")
            return False
    
    def create_phenotype_disease_relationships(self, mappings: List[Dict[str, str]]) -> bool:
        """Create relationships between phenotypes and diseases."""
        try:
            logger.info(f"Creating {len(mappings)} phenotype-disease relationships...")
            
            for mapping in mappings:
                edge = KnowledgeGraphEdge(
                    edge_id=f"pheno_disease_{mapping['phenotype_id']}_{mapping['disease_id']}",
                    source_node_id=mapping['phenotype_id'],
                    target_node_id=mapping['disease_id'],
                    relationship_type=mapping['relationship_type'],
                    properties={},
                    source="HPO-ORDO_Mapping",
                    confidence=mapping.get('confidence', 0.5)
                )
                
                if self.neo4j.create_edge(edge):
                    self.edges_created += 1
            
            logger.info(f"Successfully created {len(mappings)} phenotype-disease relationships")
            return True
        except Exception as e:
            logger.error(f"Failed to create phenotype-disease relationships: {e}")
            return False
    
    def create_clinical_entity_nodes(self, notes: List[ClinicalNote]) -> bool:
        """Create nodes for clinical entities extracted from notes."""
        try:
            logger.info(f"Creating clinical entity nodes from {len(notes)} notes...")
            
            # Collect unique entities
            unique_symptoms = set()
            unique_diseases = set()
            unique_medications = set()
            unique_procedures = set()
            
            for note in notes:
                unique_symptoms.update(note.extracted_symptoms)
                unique_diseases.update(note.extracted_diseases)
                unique_medications.update(note.extracted_medications)
                unique_procedures.update(note.extracted_procedures)
            
            # Create symptom nodes
            for symptom in unique_symptoms:
                node = KnowledgeGraphNode(
                    node_id=f"clinical_symptom_{hash(symptom)}",
                    node_type="ClinicalSymptom",
                    properties={
                        "name": symptom,
                        "source": "Clinical Notes",
                        "extraction_method": "NLP"
                    },
                    source="MIMIC-IV"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
            
            # Create disease nodes
            for disease in unique_diseases:
                node = KnowledgeGraphNode(
                    node_id=f"clinical_disease_{hash(disease)}",
                    node_type="ClinicalDisease",
                    properties={
                        "name": disease,
                        "source": "Clinical Notes",
                        "extraction_method": "NLP"
                    },
                    source="MIMIC-IV"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
            
            # Create medication nodes
            for medication in unique_medications:
                node = KnowledgeGraphNode(
                    node_id=f"clinical_medication_{hash(medication)}",
                    node_type="ClinicalMedication",
                    properties={
                        "name": medication,
                        "source": "Clinical Notes",
                        "extraction_method": "NLP"
                    },
                    source="MIMIC-IV"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
            
            # Create procedure nodes
            for procedure in unique_procedures:
                node = KnowledgeGraphNode(
                    node_id=f"clinical_procedure_{hash(procedure)}",
                    node_type="ClinicalProcedure",
                    properties={
                        "name": procedure,
                        "source": "Clinical Notes",
                        "extraction_method": "NLP"
                    },
                    source="MIMIC-IV"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
            
            logger.info(f"Successfully created clinical entity nodes")
            return True
        except Exception as e:
            logger.error(f"Failed to create clinical entity nodes: {e}")
            return False
    
    def create_patient_nodes(self, patients: List[Dict[str, Any]]) -> bool:
        """Create patient nodes in the knowledge graph."""
        try:
            logger.info(f"Creating {len(patients)} patient nodes...")
            
            for patient in patients:
                node = KnowledgeGraphNode(
                    node_id=f"patient_{patient['patient_id']}",
                    node_type="Patient",
                    properties={
                        "patient_id": patient['patient_id'],
                        "age": patient.get('age'),
                        "gender": patient.get('gender'),
                        "ethnicity": patient.get('ethnicity')
                    },
                    source="MIMIC-IV"
                )
                
                if self.neo4j.create_node(node):
                    self.nodes_created += 1
            
            logger.info(f"Successfully created {len(patients)} patient nodes")
            return True
        except Exception as e:
            logger.error(f"Failed to create patient nodes: {e}")
            return False
    
    def create_patient_entity_relationships(self, notes: List[ClinicalNote]) -> bool:
        """Create relationships between patients and clinical entities."""
        try:
            logger.info(f"Creating patient-entity relationships from {len(notes)} notes...")
            
            for note in notes:
                patient_id = f"patient_{note.patient_id}"
                
                # Create patient-symptom relationships
                for symptom in note.extracted_symptoms:
                    symptom_id = f"clinical_symptom_{hash(symptom)}"
                    edge = KnowledgeGraphEdge(
                        edge_id=f"patient_symptom_{note.patient_id}_{hash(symptom)}",
                        source_node_id=patient_id,
                        target_node_id=symptom_id,
                        relationship_type="EXHIBITS",
                        properties={
                            "note_id": note.note_id,
                            "timestamp": note.timestamp.isoformat()
                        },
                        source="MIMIC-IV",
                        confidence=0.8
                    )
                    
                    if self.neo4j.create_edge(edge):
                        self.edges_created += 1
                
                # Create patient-disease relationships
                for disease in note.extracted_diseases:
                    disease_id = f"clinical_disease_{hash(disease)}"
                    edge = KnowledgeGraphEdge(
                        edge_id=f"patient_disease_{note.patient_id}_{hash(disease)}",
                        source_node_id=patient_id,
                        target_node_id=disease_id,
                        relationship_type="HAS_DIAGNOSIS",
                        properties={
                            "note_id": note.note_id,
                            "timestamp": note.timestamp.isoformat()
                        },
                        source="MIMIC-IV",
                        confidence=0.8
                    )
                    
                    if self.neo4j.create_edge(edge):
                        self.edges_created += 1
                
                # Create patient-medication relationships
                for medication in note.extracted_medications:
                    medication_id = f"clinical_medication_{hash(medication)}"
                    edge = KnowledgeGraphEdge(
                        edge_id=f"patient_medication_{note.patient_id}_{hash(medication)}",
                        source_node_id=patient_id,
                        target_node_id=medication_id,
                        relationship_type="TAKES_MEDICATION",
                        properties={
                            "note_id": note.note_id,
                            "timestamp": note.timestamp.isoformat()
                        },
                        source="MIMIC-IV",
                        confidence=0.8
                    )
                    
                    if self.neo4j.create_edge(edge):
                        self.edges_created += 1
            
            logger.info(f"Successfully created patient-entity relationships")
            return True
        except Exception as e:
            logger.error(f"Failed to create patient-entity relationships: {e}")
            return False
    
    def create_semantic_similarity_edges(self, similarity_threshold: float = 0.8) -> bool:
        """Create edges between semantically similar entities."""
        try:
            logger.info("Creating semantic similarity edges...")
            
            # This is a simplified implementation
            # In practice, you would use more sophisticated similarity algorithms
            
            # Get all clinical symptoms
            symptoms_query = """
            MATCH (n:ClinicalSymptom)
            RETURN n.node_id as node_id, n.properties.name as name
            """
            
            result = self.neo4j.execute_cypher_query(symptoms_query)
            symptoms = [(record['node_id'], record['name']) for record in result.nodes]
            
            # Create similarity edges between symptoms
            for i, (id1, name1) in enumerate(symptoms):
                for j, (id2, name2) in enumerate(symptoms[i+1:], i+1):
                    if self._calculate_similarity(name1, name2) >= similarity_threshold:
                        edge = KnowledgeGraphEdge(
                            edge_id=f"similarity_{id1}_{id2}",
                            source_node_id=id1,
                            target_node_id=id2,
                            relationship_type="SIMILAR_TO",
                            properties={
                                "similarity_score": self._calculate_similarity(name1, name2)
                            },
                            source="Semantic_Similarity",
                            confidence=self._calculate_similarity(name1, name2)
                        )
                        
                        if self.neo4j.create_edge(edge):
                            self.edges_created += 1
            
            logger.info("Successfully created semantic similarity edges")
            return True
        except Exception as e:
            logger.error(f"Failed to create semantic similarity edges: {e}")
            return False
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts."""
        try:
            # Simple Jaccard similarity
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            
            if len(words1) == 0 or len(words2) == 0:
                return 0.0
            
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            
            return intersection / union if union > 0 else 0.0
        except Exception:
            return 0.0
    
    def build_complete_graph(self, 
                           phenotypes: List[Phenotype],
                           diseases: List[Disease],
                           mappings: List[Dict[str, str]],
                           notes: List[ClinicalNote],
                           patients: List[Dict[str, Any]]) -> bool:
        """Build the complete knowledge graph."""
        try:
            logger.info("Starting complete knowledge graph construction...")
            
            # Connect to database
            if not self.connect():
                return False
            
            # Create indexes
            if not self.neo4j.create_indexes():
                logger.warning("Failed to create indexes, continuing...")
            
            # Build graph components
            success = True
            
            # 1. Create ontology nodes
            if not self.create_phenotype_nodes(phenotypes):
                logger.error("Failed to create phenotype nodes")
                success = False
            
            if not self.create_disease_nodes(diseases):
                logger.error("Failed to create disease nodes")
                success = False
            
            # 2. Create ontology relationships
            if not self.create_phenotype_disease_relationships(mappings):
                logger.error("Failed to create phenotype-disease relationships")
                success = False
            
            # 3. Create clinical entity nodes
            if not self.create_clinical_entity_nodes(notes):
                logger.error("Failed to create clinical entity nodes")
                success = False
            
            # 4. Create patient nodes
            if not self.create_patient_nodes(patients):
                logger.error("Failed to create patient nodes")
                success = False
            
            # 5. Create patient-entity relationships
            if not self.create_patient_entity_relationships(notes):
                logger.error("Failed to create patient-entity relationships")
                success = False
            
            # 6. Create semantic similarity edges
            if not self.create_semantic_similarity_edges():
                logger.warning("Failed to create semantic similarity edges")
                # Don't fail the entire process for this
            
            if success:
                logger.info(f"Successfully built knowledge graph with {self.nodes_created} nodes and {self.edges_created} edges")
            else:
                logger.error("Knowledge graph construction completed with errors")
            
            return success
        except Exception as e:
            logger.error(f"Failed to build complete graph: {e}")
            return False
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph."""
        try:
            stats_query = """
            MATCH (n)
            RETURN 
                count(n) as total_nodes,
                count(DISTINCT labels(n)) as node_types
            """
            
            result = self.neo4j.execute_cypher_query(stats_query)
            
            if result.nodes:
                node_count = result.nodes[0].properties.get('total_nodes', 0)
                node_types = result.nodes[0].properties.get('node_types', 0)
            else:
                node_count = 0
                node_types = 0
            
            # Get edge statistics
            edge_stats_query = """
            MATCH ()-[r]->()
            RETURN 
                count(r) as total_edges,
                count(DISTINCT type(r)) as edge_types
            """
            
            edge_result = self.neo4j.execute_cypher_query(edge_stats_query)
            
            if edge_result.nodes:
                edge_count = edge_result.nodes[0].properties.get('total_edges', 0)
                edge_types = edge_result.nodes[0].properties.get('edge_types', 0)
            else:
                edge_count = 0
                edge_types = 0
            
            return {
                "total_nodes": node_count,
                "node_types": node_types,
                "total_edges": edge_count,
                "edge_types": edge_types,
                "nodes_created": self.nodes_created,
                "edges_created": self.edges_created
            }
        except Exception as e:
            logger.error(f"Failed to get graph statistics: {e}")
            return {}
    
    def clear_graph(self) -> bool:
        """Clear the entire knowledge graph."""
        try:
            logger.warning("Clearing entire knowledge graph...")
            return self.neo4j.clear_database()
        except Exception as e:
            logger.error(f"Failed to clear graph: {e}")
            return False
