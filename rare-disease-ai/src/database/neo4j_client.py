"""Neo4j database client for knowledge graph operations."""

import logging
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, AuthError
from contextlib import contextmanager

from ..config import settings
from ..models.knowledge_models import KnowledgeGraphNode, KnowledgeGraphEdge, GraphQueryResult

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Neo4j client for knowledge graph operations."""
    
    def __init__(self):
        """Initialize Neo4j client."""
        self.uri = settings.neo4j_uri
        self.user = settings.neo4j_user
        self.password = settings.neo4j_password
        self.driver = None
        
    def connect(self) -> bool:
        """Connect to Neo4j database."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
            # Test connection
            with self.driver.session() as session:
                session.run("RETURN 1")
            logger.info("Successfully connected to Neo4j")
            return True
        except (ServiceUnavailable, AuthError) as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            return False
    
    def close(self):
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")
    
    @contextmanager
    def get_session(self):
        """Get Neo4j session context manager."""
        if not self.driver:
            raise RuntimeError("Neo4j driver not initialized. Call connect() first.")
        
        session = self.driver.session()
        try:
            yield session
        finally:
            session.close()
    
    def create_node(self, node: KnowledgeGraphNode) -> bool:
        """Create a single node in the knowledge graph."""
        try:
            with self.get_session() as session:
                query = """
                CREATE (n:Node {
                    node_id: $node_id,
                    node_type: $node_type,
                    properties: $properties,
                    created_at: datetime($created_at),
                    updated_at: datetime($updated_at),
                    source: $source
                })
                RETURN n
                """
                
                result = session.run(query, {
                    "node_id": node.node_id,
                    "node_type": node.node_type,
                    "properties": node.properties,
                    "created_at": node.created_at.isoformat(),
                    "updated_at": node.updated_at.isoformat(),
                    "source": node.source
                })
                
                return result.single() is not None
        except Exception as e:
            logger.error(f"Failed to create node {node.node_id}: {e}")
            return False
    
    def create_edge(self, edge: KnowledgeGraphEdge) -> bool:
        """Create a single edge in the knowledge graph."""
        try:
            with self.get_session() as session:
                query = """
                MATCH (source:Node {node_id: $source_node_id})
                MATCH (target:Node {node_id: $target_node_id})
                CREATE (source)-[r:RELATIONSHIP {
                    edge_id: $edge_id,
                    relationship_type: $relationship_type,
                    properties: $properties,
                    created_at: datetime($created_at),
                    updated_at: datetime($updated_at),
                    source: $source,
                    confidence: $confidence
                }]->(target)
                RETURN r
                """
                
                result = session.run(query, {
                    "edge_id": edge.edge_id,
                    "source_node_id": edge.source_node_id,
                    "target_node_id": edge.target_node_id,
                    "relationship_type": edge.relationship_type,
                    "properties": edge.properties,
                    "created_at": edge.created_at.isoformat(),
                    "updated_at": edge.updated_at.isoformat(),
                    "source": edge.source,
                    "confidence": edge.confidence
                })
                
                return result.single() is not None
        except Exception as e:
            logger.error(f"Failed to create edge {edge.edge_id}: {e}")
            return False
    
    def execute_cypher_query(self, cypher_query: str, parameters: Dict[str, Any] = None) -> GraphQueryResult:
        """Execute a Cypher query and return results."""
        try:
            with self.get_session() as session:
                start_time = time.time()
                result = session.run(cypher_query, parameters or {})
                
                nodes = []
                edges = []
                paths = []
                
                for record in result:
                    # Extract nodes
                    for key, value in record.items():
                        if isinstance(value, dict) and 'node_id' in value:
                            node = KnowledgeGraphNode(
                                node_id=value.get('node_id'),
                                node_type=value.get('node_type', 'unknown'),
                                properties=value.get('properties', {}),
                                created_at=value.get('created_at', datetime.now()),
                                updated_at=value.get('updated_at', datetime.now()),
                                source=value.get('source', 'unknown')
                            )
                            nodes.append(node)
                
                execution_time = time.time() - start_time
                
                return GraphQueryResult(
                    result_id=f"query_{int(time.time())}",
                    query_id="manual_query",
                    nodes=nodes,
                    edges=edges,
                    paths=paths,
                    execution_time=execution_time,
                    result_count=len(nodes)
                )
        except Exception as e:
            logger.error(f"Failed to execute Cypher query: {e}")
            return GraphQueryResult(
                result_id=f"error_{int(time.time())}",
                query_id="manual_query",
                nodes=[],
                edges=[],
                paths=[],
                execution_time=0.0,
                result_count=0
            )
    
    def find_diseases_by_symptoms(self, symptom_ids: List[str], max_results: int = 10) -> List[Dict[str, Any]]:
        """Find diseases associated with given symptoms."""
        try:
            with self.get_session() as session:
                query = """
                MATCH (s:Symptom)-[r:ASSOCIATED_WITH]->(d:Disease)
                WHERE s.node_id IN $symptom_ids
                WITH d, count(s) as symptom_count, collect(s.name) as matched_symptoms
                ORDER BY symptom_count DESC
                LIMIT $max_results
                RETURN d.node_id as disease_id, 
                       d.name as disease_name,
                       d.properties as disease_properties,
                       symptom_count,
                       matched_symptoms
                """
                
                result = session.run(query, {
                    "symptom_ids": symptom_ids,
                    "max_results": max_results
                })
                
                diseases = []
                for record in result:
                    diseases.append({
                        "disease_id": record["disease_id"],
                        "disease_name": record["disease_name"],
                        "disease_properties": record["disease_properties"],
                        "symptom_count": record["symptom_count"],
                        "matched_symptoms": record["matched_symptoms"]
                    })
                
                return diseases
        except Exception as e:
            logger.error(f"Failed to find diseases by symptoms: {e}")
            return []
    
    def find_symptoms_by_disease(self, disease_id: str) -> List[Dict[str, Any]]:
        """Find symptoms associated with a specific disease."""
        try:
            with self.get_session() as session:
                query = """
                MATCH (d:Disease {node_id: $disease_id})-[r:ASSOCIATED_WITH]->(s:Symptom)
                RETURN s.node_id as symptom_id,
                       s.name as symptom_name,
                       s.properties as symptom_properties,
                       r.confidence as confidence
                ORDER BY r.confidence DESC
                """
                
                result = session.run(query, {"disease_id": disease_id})
                
                symptoms = []
                for record in result:
                    symptoms.append({
                        "symptom_id": record["symptom_id"],
                        "symptom_name": record["symptom_name"],
                        "symptom_properties": record["symptom_properties"],
                        "confidence": record["confidence"]
                    })
                
                return symptoms
        except Exception as e:
            logger.error(f"Failed to find symptoms by disease: {e}")
            return []
    
    def get_disease_pathway(self, disease_id: str, max_depth: int = 3) -> List[Dict[str, Any]]:
        """Get the pathway from symptoms to disease with intermediate steps."""
        try:
            with self.get_session() as session:
                query = """
                MATCH path = (s:Symptom)-[*1..$max_depth]-(d:Disease {node_id: $disease_id})
                WHERE s.node_type = 'symptom'
                RETURN path, length(path) as path_length
                ORDER BY path_length ASC
                LIMIT 20
                """
                
                result = session.run(query, {
                    "disease_id": disease_id,
                    "max_depth": max_depth
                })
                
                pathways = []
                for record in result:
                    path = record["path"]
                    path_length = record["path_length"]
                    
                    # Extract nodes and relationships from path
                    nodes = []
                    relationships = []
                    
                    for i, node in enumerate(path.nodes):
                        nodes.append({
                            "node_id": node.get("node_id"),
                            "node_type": node.get("node_type"),
                            "name": node.get("name"),
                            "properties": node.get("properties", {})
                        })
                    
                    for i, rel in enumerate(path.relationships):
                        relationships.append({
                            "relationship_type": rel.get("relationship_type"),
                            "properties": rel.get("properties", {}),
                            "confidence": rel.get("confidence")
                        })
                    
                    pathways.append({
                        "path_length": path_length,
                        "nodes": nodes,
                        "relationships": relationships
                    })
                
                return pathways
        except Exception as e:
            logger.error(f"Failed to get disease pathway: {e}")
            return []
    
    def create_indexes(self) -> bool:
        """Create indexes for better query performance."""
        try:
            with self.get_session() as session:
                indexes = [
                    "CREATE INDEX node_id_index IF NOT EXISTS FOR (n:Node) ON (n.node_id)",
                    "CREATE INDEX node_type_index IF NOT EXISTS FOR (n:Node) ON (n.node_type)",
                    "CREATE INDEX symptom_index IF NOT EXISTS FOR (s:Symptom) ON (s.node_id)",
                    "CREATE INDEX disease_index IF NOT EXISTS FOR (d:Disease) ON (d.node_id)",
                    "CREATE INDEX gene_index IF NOT EXISTS FOR (g:Gene) ON (g.node_id)"
                ]
                
                for index_query in indexes:
                    session.run(index_query)
                
                logger.info("Successfully created Neo4j indexes")
                return True
        except Exception as e:
            logger.error(f"Failed to create indexes: {e}")
            return False
    
    def clear_database(self) -> bool:
        """Clear all data from the database (use with caution!)."""
        try:
            with self.get_session() as session:
                session.run("MATCH (n) DETACH DELETE n")
                logger.warning("Neo4j database cleared")
                return True
        except Exception as e:
            logger.error(f"Failed to clear database: {e}")
            return False


# Global Neo4j client instance
neo4j_client = Neo4jClient()
