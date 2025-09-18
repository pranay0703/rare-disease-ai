"""Graph query module for knowledge graph operations."""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from ..database.neo4j_client import neo4j_client
from ..models.knowledge_models import GraphQuery, GraphQueryResult

logger = logging.getLogger(__name__)


class GraphQueries:
    """Graph query interface for the knowledge graph."""
    
    def __init__(self):
        """Initialize graph queries."""
        self.neo4j = neo4j_client
    
    def connect(self) -> bool:
        """Connect to Neo4j database."""
        return self.neo4j.connect()
    
    def find_diseases_by_symptoms(self, symptoms: List[str], max_results: int = 10) -> List[Dict[str, Any]]:
        """Find diseases associated with given symptoms."""
        try:
            # First, find clinical symptoms that match the input
            clinical_symptoms = []
            for symptom in symptoms:
                symptom_query = """
                MATCH (n:ClinicalSymptom)
                WHERE toLower(n.properties.name) CONTAINS toLower($symptom)
                RETURN n.node_id as symptom_id, n.properties.name as symptom_name
                LIMIT 5
                """
                
                result = self.neo4j.execute_cypher_query(symptom_query, {"symptom": symptom})
                for node in result.nodes:
                    clinical_symptoms.append(node.properties['symptom_id'])
            
            if not clinical_symptoms:
                logger.warning(f"No clinical symptoms found for input: {symptoms}")
                return []
            
            # Find diseases through phenotype relationships
            disease_query = """
            MATCH (cs:ClinicalSymptom)-[r1:SIMILAR_TO*0..2]-(p:Phenotype)-[r2:ASSOCIATED_WITH]-(d:Disease)
            WHERE cs.node_id IN $clinical_symptoms
            WITH d, count(DISTINCT cs) as symptom_count, 
                 collect(DISTINCT cs.properties.name) as matched_symptoms,
                 collect(DISTINCT p.properties.name) as matched_phenotypes
            ORDER BY symptom_count DESC
            LIMIT $max_results
            RETURN d.node_id as disease_id,
                   d.properties.name as disease_name,
                   d.properties.definition as disease_definition,
                   d.properties.category as disease_category,
                   d.properties.prevalence as prevalence,
                   d.properties.is_rare as is_rare,
                   symptom_count,
                   matched_symptoms,
                   matched_phenotypes
            """
            
            result = self.neo4j.execute_cypher_query(disease_query, {
                "clinical_symptoms": clinical_symptoms,
                "max_results": max_results
            })
            
            diseases = []
            for node in result.nodes:
                diseases.append({
                    "disease_id": node.properties['disease_id'],
                    "disease_name": node.properties['disease_name'],
                    "disease_definition": node.properties.get('disease_definition', ''),
                    "disease_category": node.properties.get('disease_category', ''),
                    "prevalence": node.properties.get('prevalence', ''),
                    "is_rare": node.properties.get('is_rare', True),
                    "symptom_count": node.properties.get('symptom_count', 0),
                    "matched_symptoms": node.properties.get('matched_symptoms', []),
                    "matched_phenotypes": node.properties.get('matched_phenotypes', [])
                })
            
            return diseases
        except Exception as e:
            logger.error(f"Failed to find diseases by symptoms: {e}")
            return []
    
    def find_symptoms_by_disease(self, disease_id: str) -> List[Dict[str, Any]]:
        """Find symptoms associated with a specific disease."""
        try:
            query = """
            MATCH (d:Disease {node_id: $disease_id})-[r:ASSOCIATED_WITH]-(p:Phenotype)
            OPTIONAL MATCH (p)-[r2:SIMILAR_TO*0..2]-(cs:ClinicalSymptom)
            RETURN p.node_id as phenotype_id,
                   p.properties.name as phenotype_name,
                   p.properties.definition as phenotype_definition,
                   p.properties.frequency as frequency,
                   collect(DISTINCT cs.properties.name) as clinical_symptoms,
                   r.confidence as confidence
            ORDER BY r.confidence DESC
            """
            
            result = self.neo4j.execute_cypher_query(query, {"disease_id": disease_id})
            
            symptoms = []
            for node in result.nodes:
                symptoms.append({
                    "phenotype_id": node.properties['phenotype_id'],
                    "phenotype_name": node.properties['phenotype_name'],
                    "phenotype_definition": node.properties.get('phenotype_definition', ''),
                    "frequency": node.properties.get('frequency', ''),
                    "clinical_symptoms": node.properties.get('clinical_symptoms', []),
                    "confidence": node.properties.get('confidence', 0.0)
                })
            
            return symptoms
        except Exception as e:
            logger.error(f"Failed to find symptoms by disease: {e}")
            return []
    
    def get_disease_pathway(self, disease_id: str, max_depth: int = 3) -> List[Dict[str, Any]]:
        """Get the pathway from symptoms to disease with intermediate steps."""
        try:
            query = """
            MATCH path = (cs:ClinicalSymptom)-[r*1..$max_depth]-(d:Disease {node_id: $disease_id})
            WHERE cs.node_type = 'ClinicalSymptom'
            WITH path, length(path) as path_length
            ORDER BY path_length ASC
            LIMIT 20
            RETURN path, path_length
            """
            
            result = self.neo4j.execute_cypher_query(query, {
                "disease_id": disease_id,
                "max_depth": max_depth
            })
            
            pathways = []
            for node in result.nodes:
                # This is a simplified pathway extraction
                # In practice, you would parse the path more thoroughly
                pathways.append({
                    "path_length": node.properties.get('path_length', 0),
                    "path_description": f"Pathway to {disease_id}",
                    "confidence": 0.8  # Placeholder
                })
            
            return pathways
        except Exception as e:
            logger.error(f"Failed to get disease pathway: {e}")
            return []
    
    def find_similar_patients(self, patient_id: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Find patients with similar symptoms and conditions."""
        try:
            query = """
            MATCH (p:Patient {node_id: $patient_id})-[r1:EXHIBITS]->(cs1:ClinicalSymptom)
            MATCH (p2:Patient)-[r2:EXHIBITS]->(cs2:ClinicalSymptom)
            WHERE p2.node_id <> $patient_id
            AND (cs1)-[:SIMILAR_TO*0..2]-(cs2)
            WITH p2, count(DISTINCT cs1) as common_symptoms,
                 collect(DISTINCT cs1.properties.name) as patient_symptoms,
                 collect(DISTINCT cs2.properties.name) as similar_symptoms
            ORDER BY common_symptoms DESC
            LIMIT $max_results
            RETURN p2.node_id as patient_id,
                   p2.properties.age as age,
                   p2.properties.gender as gender,
                   common_symptoms,
                   patient_symptoms,
                   similar_symptoms
            """
            
            result = self.neo4j.execute_cypher_query(query, {
                "patient_id": f"patient_{patient_id}",
                "max_results": max_results
            })
            
            similar_patients = []
            for node in result.nodes:
                similar_patients.append({
                    "patient_id": node.properties['patient_id'].replace('patient_', ''),
                    "age": node.properties.get('age'),
                    "gender": node.properties.get('gender'),
                    "common_symptoms": node.properties.get('common_symptoms', 0),
                    "patient_symptoms": node.properties.get('patient_symptoms', []),
                    "similar_symptoms": node.properties.get('similar_symptoms', [])
                })
            
            return similar_patients
        except Exception as e:
            logger.error(f"Failed to find similar patients: {e}")
            return []
    
    def get_patient_clinical_summary(self, patient_id: str) -> Dict[str, Any]:
        """Get a comprehensive clinical summary for a patient."""
        try:
            # Get patient basic info
            patient_query = """
            MATCH (p:Patient {node_id: $patient_id})
            RETURN p.properties as patient_info
            """
            
            patient_result = self.neo4j.execute_cypher_query(patient_query, {
                "patient_id": f"patient_{patient_id}"
            })
            
            if not patient_result.nodes:
                return {"error": "Patient not found"}
            
            patient_info = patient_result.nodes[0].properties
            
            # Get symptoms
            symptoms_query = """
            MATCH (p:Patient {node_id: $patient_id})-[r:EXHIBITS]->(cs:ClinicalSymptom)
            RETURN cs.properties.name as symptom_name, r.properties.timestamp as timestamp
            ORDER BY r.properties.timestamp DESC
            """
            
            symptoms_result = self.neo4j.execute_cypher_query(symptoms_query, {
                "patient_id": f"patient_{patient_id}"
            })
            
            symptoms = [node.properties for node in symptoms_result.nodes]
            
            # Get diseases
            diseases_query = """
            MATCH (p:Patient {node_id: $patient_id})-[r:HAS_DIAGNOSIS]->(cd:ClinicalDisease)
            RETURN cd.properties.name as disease_name, r.properties.timestamp as timestamp
            ORDER BY r.properties.timestamp DESC
            """
            
            diseases_result = self.neo4j.execute_cypher_query(diseases_query, {
                "patient_id": f"patient_{patient_id}"
            })
            
            diseases = [node.properties for node in diseases_result.nodes]
            
            # Get medications
            medications_query = """
            MATCH (p:Patient {node_id: $patient_id})-[r:TAKES_MEDICATION]->(cm:ClinicalMedication)
            RETURN cm.properties.name as medication_name, r.properties.timestamp as timestamp
            ORDER BY r.properties.timestamp DESC
            """
            
            medications_result = self.neo4j.execute_cypher_query(medications_query, {
                "patient_id": f"patient_{patient_id}"
            })
            
            medications = [node.properties for node in medications_result.nodes]
            
            return {
                "patient_info": patient_info,
                "symptoms": symptoms,
                "diseases": diseases,
                "medications": medications,
                "summary": {
                    "total_symptoms": len(symptoms),
                    "total_diseases": len(diseases),
                    "total_medications": len(medications)
                }
            }
        except Exception as e:
            logger.error(f"Failed to get patient clinical summary: {e}")
            return {"error": str(e)}
    
    def search_entities(self, search_term: str, entity_type: str = None, max_results: int = 20) -> List[Dict[str, Any]]:
        """Search for entities in the knowledge graph."""
        try:
            if entity_type:
                query = """
                MATCH (n)
                WHERE labels(n) CONTAINS $entity_type
                AND toLower(n.properties.name) CONTAINS toLower($search_term)
                RETURN n.node_id as entity_id,
                       labels(n) as entity_types,
                       n.properties.name as entity_name,
                       n.properties.definition as entity_definition,
                       n.properties.source as source
                ORDER BY n.properties.name
                LIMIT $max_results
                """
                
                result = self.neo4j.execute_cypher_query(query, {
                    "search_term": search_term,
                    "entity_type": entity_type,
                    "max_results": max_results
                })
            else:
                query = """
                MATCH (n)
                WHERE toLower(n.properties.name) CONTAINS toLower($search_term)
                RETURN n.node_id as entity_id,
                       labels(n) as entity_types,
                       n.properties.name as entity_name,
                       n.properties.definition as entity_definition,
                       n.properties.source as source
                ORDER BY n.properties.name
                LIMIT $max_results
                """
                
                result = self.neo4j.execute_cypher_query(query, {
                    "search_term": search_term,
                    "max_results": max_results
                })
            
            entities = []
            for node in result.nodes:
                entities.append({
                    "entity_id": node.properties['entity_id'],
                    "entity_types": node.properties.get('entity_types', []),
                    "entity_name": node.properties['entity_name'],
                    "entity_definition": node.properties.get('entity_definition', ''),
                    "source": node.properties.get('source', '')
                })
            
            return entities
        except Exception as e:
            logger.error(f"Failed to search entities: {e}")
            return []
    
    def get_entity_relationships(self, entity_id: str, max_depth: int = 2) -> Dict[str, Any]:
        """Get relationships for a specific entity."""
        try:
            query = """
            MATCH (n {node_id: $entity_id})-[r*1..$max_depth]-(related)
            RETURN n, r, related
            LIMIT 100
            """
            
            result = self.neo4j.execute_cypher_query(query, {
                "entity_id": entity_id,
                "max_depth": max_depth
            })
            
            relationships = {
                "entity_id": entity_id,
                "related_entities": [],
                "relationship_types": set()
            }
            
            for node in result.nodes:
                # This is a simplified relationship extraction
                # In practice, you would parse the relationships more thoroughly
                relationships["related_entities"].append({
                    "entity_id": "placeholder",
                    "entity_name": "placeholder",
                    "relationship_type": "placeholder"
                })
            
            relationships["relationship_types"] = list(relationships["relationship_types"])
            
            return relationships
        except Exception as e:
            logger.error(f"Failed to get entity relationships: {e}")
            return {"error": str(e)}
    
    def execute_custom_query(self, cypher_query: str, parameters: Dict[str, Any] = None) -> GraphQueryResult:
        """Execute a custom Cypher query."""
        try:
            return self.neo4j.execute_cypher_query(cypher_query, parameters or {})
        except Exception as e:
            logger.error(f"Failed to execute custom query: {e}")
            return GraphQueryResult(
                result_id=f"error_{int(datetime.now().timestamp())}",
                query_id="custom_query",
                nodes=[],
                edges=[],
                paths=[],
                execution_time=0.0,
                result_count=0
            )
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics."""
        try:
            # Node statistics
            node_stats_query = """
            MATCH (n)
            RETURN 
                count(n) as total_nodes,
                count(DISTINCT labels(n)) as node_type_count,
                labels(n) as node_types
            """
            
            node_result = self.neo4j.execute_cypher_query(node_stats_query)
            
            # Edge statistics
            edge_stats_query = """
            MATCH ()-[r]->()
            RETURN 
                count(r) as total_edges,
                count(DISTINCT type(r)) as edge_type_count,
                type(r) as edge_types
            """
            
            edge_result = self.neo4j.execute_cypher_query(edge_stats_query)
            
            # Get node type distribution
            node_type_query = """
            MATCH (n)
            RETURN labels(n) as node_type, count(n) as count
            ORDER BY count DESC
            """
            
            node_type_result = self.neo4j.execute_cypher_query(node_type_query)
            
            # Get edge type distribution
            edge_type_query = """
            MATCH ()-[r]->()
            RETURN type(r) as edge_type, count(r) as count
            ORDER BY count DESC
            """
            
            edge_type_result = self.neo4j.execute_cypher_query(edge_type_query)
            
            return {
                "total_nodes": node_result.nodes[0].properties.get('total_nodes', 0) if node_result.nodes else 0,
                "total_edges": edge_result.nodes[0].properties.get('total_edges', 0) if edge_result.nodes else 0,
                "node_type_count": node_result.nodes[0].properties.get('node_type_count', 0) if node_result.nodes else 0,
                "edge_type_count": edge_result.nodes[0].properties.get('edge_type_count', 0) if edge_result.nodes else 0,
                "node_type_distribution": [node.properties for node in node_type_result.nodes],
                "edge_type_distribution": [node.properties for node in edge_type_result.nodes]
            }
        except Exception as e:
            logger.error(f"Failed to get graph statistics: {e}")
            return {}
